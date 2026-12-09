from __future__ import annotations

import concurrent.futures
import ctypes
import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from app.core.paths import get_src_dir, get_worker_script_path
from app.inference.contracts import (
    PROTOCOL_VERSION,
    ArtifactPolicy,
    DevicePolicy,
    InferenceDevice,
    JobPhase,
    LoadCommandPayload,
)
from app.inference.engine import WorkerClient, WorkerEvent, WorkerResponse
from app.inference.job import Job, JobStatus
from app.inference.job_builder import JobPreparationService, build_legacy_bs_roformer_spec, cleanup_orphan_staging
from app.inference.queue_manager import QueueManager
from app.inference.worker_process import ProgressStream, SessionState, _handle_load
from app.storage.settings import AppSettings


def _make_dummy_audio(path: Path, data: bytes = b"RIFF0000WAVEfmt ") -> Path:
    _ = path.write_bytes(data)
    return path


def _wait_until(predicate: Any, timeout: float = 10.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _is_pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        _SYNCHRONIZE = 0x00100000
        _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(_SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            wait_res = kernel32.WaitForSingleObject(handle, 0)
            return wait_res == 0x00000102  # WAIT_TIMEOUT -> still running
        finally:
            _ = kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _write_test_worker(script_path: Path, behavior_body: str) -> Path:
    """Writes a self-contained IPC v1 worker script importing real app.inference contracts."""
    src_dir = get_src_dir()
    code = f"""from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, {str(src_dir)!r})

from app.inference.contracts import (
    PROTOCOL_VERSION,
    ErrorDetail,
    ExportedFileInfo,
    InferDoneEventPayload,
    InferStartEventPayload,
    InputFingerprint,
    JobRequestSnapshot,
    JobResult,
    LoadCommandPayload,
    LoadResponseData,
    ModelLoadedEventPayload,
    ModelLoadingEventPayload,
    ProgressEventPayload,
    PublishManifest,
    ReadyEventPayload,
    StageEventPayload,
    compute_result_compat_digest,
    validate_ipc_envelope,
)
from app.inference.file_lock import ExclusiveFileLock
from app.models.contracts import SCHEMA_VERSION

def emit(obj: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(obj, allow_nan=False) + "\\n")
    sys.stdout.flush()

def emit_event(gen_id: int, req_id: str | None, job_id: str | None, event: str, payload: dict[str, object]) -> None:
    msg = {{
        "protocol_version": PROTOCOL_VERSION,
        "generation_id": gen_id,
        "req_id": req_id,
        "job_id": job_id,
        "event": event,
        "payload": payload,
    }}
    validate_ipc_envelope(msg)
    emit(msg)

def reply(gen_id: int, req_id: str, response_for: str, job_id: str | None, status: str, data: object = None, error: ErrorDetail | None = None) -> None:
    msg = {{
        "protocol_version": PROTOCOL_VERSION,
        "req_id": req_id,
        "generation_id": gen_id,
        "response_for": response_for,
        "status": status,
        "job_id": job_id,
        "data": data,
        "error": error.to_dict() if error is not None else None,
    }}
    validate_ipc_envelope(msg, expected_command=response_for)
    emit(msg)

{behavior_body}
"""
    _ = script_path.write_text(code, encoding="utf-8")
    return script_path


_STANDARD_WORKER_BODY = """
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--generation", type=int, default=0)
    args = parser.parse_args()
    gen_id = int(args.generation)
    mode = os.environ.get("TEST_WORKER_MODE", "normal")
    log_file = os.environ.get("TEST_WORKER_LOG", "")
    marker_file = os.environ.get("TEST_MARKER_FILE", "")
    gate_file = os.environ.get("TEST_GATE_FILE", "")

    if mode == "exit_before_ready":
        sys.exit(2)
    if mode == "hang_before_ready":
        time.sleep(10.0)
        return

    emit_event(
        gen_id,
        None,
        None,
        "ready",
        ReadyEventPayload(available_backends=("pymss_engine",), unavailable_backends={}).to_dict(),
    )

    grandchild_proc = None
    if mode == "spawn_grandchild":
        grandchild_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        if marker_file:
            Path(marker_file).write_text(str(grandchild_proc.pid), encoding="utf-8")

    loaded_device = "cpu"
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        req = validate_ipc_envelope(json.loads(line))
        cmd = req["command"]
        req_id = req["req_id"]
        job_id = req.get("job_id")
        if log_file:
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({"gen": gen_id, "cmd": cmd, "job_id": job_id, "req": req}) + "\\n")

        if cmd == "exit":
            reply(gen_id, req_id, "exit", None, "success", None)
            if grandchild_proc is not None and grandchild_proc.poll() is None:
                grandchild_proc.kill()
            return

        if cmd == "load":
            pl = LoadCommandPayload.from_dict(req["payload"])
            loaded_device = "cuda:0" if (mode == "simulate_cuda" and pl.device_policy.requested_device.value in ("cuda", "cuda:0", "auto")) else "cpu"
            reply_job_id = "wrong-job-id" if mode == "mismatch_job_id" else job_id
            resp_model_id = "other-model-id" if mode == "mismatch_load_meta" else pl.model_spec.id
            emit_event(gen_id, req_id, job_id, "model_loading", ModelLoadingEventPayload(pl.model_spec.id, pl.model_spec.revision, pl.model_spec.backend_id).to_dict())
            emit_event(gen_id, req_id, job_id, "model_loaded", ModelLoadedEventPayload(pl.model_spec.id, pl.model_spec.revision, pl.model_spec.backend_id, loaded_device, False).to_dict())
            reply(gen_id, req_id, "load", reply_job_id, "success", LoadResponseData(resp_model_id, pl.model_spec.revision, pl.model_spec.backend_id, loaded_device, "1.0.0", False).to_dict())
            continue

        if cmd == "infer":
            snap = JobRequestSnapshot.from_dict(req["snapshot"])
            emit_event(gen_id, req_id, snap.job_id, "infer_start", InferStartEventPayload(snap.input_file, snap.model_spec_snapshot.id).to_dict())
            emit_event(gen_id, req_id, snap.job_id, "stage", StageEventPayload("separating", "Separating").to_dict())

            raw = Path(snap.input_file).read_bytes()
            actual_fp = InputFingerprint(size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            if actual_fp != snap.input_fingerprint:
                emit_event(gen_id, req_id, snap.job_id, "infer_done", InferDoneEventPayload(snap.input_file, "error").to_dict())
                reply(gen_id, req_id, "infer", snap.job_id, "error", None, ErrorDetail("INPUT_FILE_MODIFIED", "Input modified", False))
                continue

            base_dir = Path(snap.output_policy.base_dir)
            base_dir.mkdir(parents=True, exist_ok=True)
            staging_dir = base_dir / f".staging-{snap.job_id}"
            staging_lock_path = base_dir / f".staging-{snap.job_id}.lock"
            target_dir = Path(snap.output_policy.target_dir)

            if mode == "slow_on_first_gen" and gen_id == 1:
                if marker_file:
                    Path(marker_file).write_text(f"gen={gen_id};job={snap.job_id}", encoding="utf-8")
                time.sleep(30.0)
                continue

            with ExclusiveFileLock(staging_lock_path, timeout_sec=5.0, cleanup_on_exit=True):
                staging_dir.mkdir(parents=True, exist_ok=True)
                stem_filename = f"{snap.output_policy.safe_track_stem}_vocals.wav"
                stem_stage = staging_dir / stem_filename
                stem_stage.write_bytes(b"WAVESTEMDATA")
                created = (
                    ExportedFileInfo(
                        stem="vocals",
                        kind="stem",
                        path=str(target_dir / stem_filename),
                        format=snap.export_policy.format.value,
                        sample_rate=44100,
                        channels=2,
                        duration_samples=1024,
                        peak=0.5,
                        size_bytes=stem_stage.stat().st_size,
                    ),
                )
                if mode == "crash_before_commit":
                    if marker_file:
                        Path(marker_file).write_text("before_commit", encoding="utf-8")
                    os._exit(1)

                compat = compute_result_compat_digest(
                    input_fingerprint=snap.input_fingerprint,
                    model_id=snap.model_spec_snapshot.id,
                    revision=snap.model_spec_snapshot.revision,
                    spec_digest=snap.spec_digest,
                    resolved_options=dict(snap.model_options),
                    resolved_device=loaded_device,
                    precision="fp32",
                    seed=None,
                    derived_outputs_enabled=snap.derived_outputs_enabled,
                    export_policy=snap.export_policy,
                    backend_runtime_version="1.0.0",
                )
                manifest = PublishManifest(
                    schema_version=SCHEMA_VERSION,
                    job_id=snap.job_id,
                    committed_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    request_digest=snap.request_digest,
                    result_compat_digest=compat,
                    spec_digest=snap.spec_digest,
                    model_id=snap.model_spec_snapshot.id,
                    revision=snap.model_spec_snapshot.revision,
                    resolved_device=loaded_device,
                    resolved_options=dict(snap.model_options),
                    input_fingerprint=snap.input_fingerprint,
                    source_sample_rate=44100,
                    processing_sample_rate=44100,
                    export_sample_rate=44100,
                    attenuation_factor=1.0,
                    created_files=created,
                )
                (staging_dir / "manifest.json").write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
                os.replace(staging_dir, target_dir)

            if mode == "crash_after_commit_no_export_event":
                os._exit(1)

            if mode == "pause_after_commit":
                if marker_file:
                    Path(marker_file).write_text("committed", encoding="utf-8")
                if gate_file:
                    while not Path(gate_file).exists():
                        time.sleep(0.05)

            emit_event(gen_id, req_id, snap.job_id, "stage", StageEventPayload("exporting", "Done").to_dict())
            res = JobResult(
                job_id=snap.job_id,
                status="Finished",
                output_dir=str(target_dir),
                manifest_path=str(target_dir / "manifest.json"),
                resolved_device=loaded_device,
                resolved_options=dict(snap.model_options),
                source_sample_rate=44100,
                processing_sample_rate=44100,
                export_sample_rate=44100,
                attenuation_factor=1.0,
                skipped_existing=False,
                reused_from_job_id=None,
                created_files=created,
                existing_files=(),
            )
            emit_event(gen_id, req_id, snap.job_id, "infer_done", InferDoneEventPayload(snap.input_file, "success").to_dict())
            reply(gen_id, req_id, "infer", snap.job_id, "success", res.to_dict())

if __name__ == "__main__":
    main()
"""


def test_phase2_real_worker_process_ready_and_ipc_exchange() -> None:
    events: list[WorkerEvent] = []
    client = WorkerClient(
        events.append,
        python_exe=Path(sys.executable),
        worker_script=get_worker_script_path(),
        src_dir=get_src_dir(),
        startup_timeout_sec=15.0,
    )
    try:
        assert client.start() is True
        assert client.generation_id == 1
        assert client.ready_payload is not None
        assert "pymss_engine" in client.ready_payload.available_backends
        assert any(e.event == "ready" and e.generation_id == 1 for e in events)

        # Send real IPC v1 LOAD command in offline_mode for uncached model -> structured ARTIFACT_OFFLINE_MISSING error
        spec = build_legacy_bs_roformer_spec("nonexistent-offline-model")
        resp_box: list[WorkerResponse] = []
        done = threading.Event()

        def _on_resp(resp: WorkerResponse) -> None:
            resp_box.append(resp)
            done.set()

        req_id = client.send_command(
            "load",
            job_id=None,
            payload=LoadCommandPayload(
                model_spec=spec,
                device_policy=DevicePolicy(requested_device=InferenceDevice.CPU),
                artifact_policy=ArtifactPolicy(offline_mode=True),
                load_options={"precision": "fp32"},
            ),
            callback=_on_resp,
        )
        assert req_id is not None
        assert done.wait(timeout=10.0)
        assert len(resp_box) == 1
        resp = resp_box[0]
        assert resp.generation_id == 1
        assert resp.response_for == "load"
        assert resp.status == "error"
        assert resp.error is not None
        assert resp.error.code == "ARTIFACT_OFFLINE_MISSING"

        # Restart increments generation_id monotonically
        client.stop()
        assert client.start() is True
        assert client.generation_id == 2
    finally:
        client.stop()


def test_phase2_snapshot_isolation_and_input_tampering_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_script = _write_test_worker(tmp_path / "test_worker.py", _STANDARD_WORKER_BODY)
    log_path = tmp_path / "worker.log"
    monkeypatch.setenv("TEST_WORKER_MODE", "normal")
    monkeypatch.setenv("TEST_WORKER_LOG", str(log_path))

    audio_a = _make_dummy_audio(tmp_path / "song_a.wav", b"AUDIO_A_ORIGINAL")
    audio_b = _make_dummy_audio(tmp_path / "song_b.wav", b"AUDIO_B_ORIGINAL")
    out_dir = tmp_path / "out"

    settings = AppSettings(
        output_folder=str(out_dir),
        selected_model="bs_roformer_vocals",
        chunk_size_preset="Small",
        overlap=2,
        device="cpu",
    )
    qm = QueueManager(
        settings,
        lambda _j: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
    )
    try:
        spec_a = build_legacy_bs_roformer_spec("model-a")
        job_a = qm.add_job(str(audio_a), str(out_dir), "model-a", model_spec=spec_a, raw_options={"chunk_preset": "small", "roformer_overlap": 2})

        # Mutate GUI / SettingsManager and invoke legacy mutators -> Job A snapshot must stay intact
        settings.chunk_size_preset = "Huge"
        settings.overlap = 8
        settings.selected_model = "model-other"
        qm.update_pending_model("model-other")
        qm.update_pending_output_dir(str(tmp_path / "wrong_out"), subfolder=True)
        assert job_a.model_id == spec_a.id
        assert job_a.snapshot is not None
        assert dict(job_a.snapshot.model_options) == {"chunk_preset": "small", "roformer_overlap": 2}

        # Queue Job B, then tamper with audio_b before running
        job_b = qm.add_job(str(audio_b), str(out_dir), "model-a", model_spec=spec_a)
        _ = audio_b.write_bytes(b"AUDIO_B_TAMPERED")

        qm.start_processing()
        assert _wait_until(lambda: job_a.is_terminal and job_b.is_terminal, timeout=15.0)
        qm.process_ui_events()

        assert job_a.phase == JobPhase.FINISHED
        assert job_a.status == JobStatus.FINISHED
        assert job_a.result is not None

        assert job_b.phase == JobPhase.FAILED
        assert job_b.status == JobStatus.FAILED
        assert job_b.error_detail is not None
        assert job_b.error_detail.code == "INPUT_FILE_MODIFIED"

        # Verify worker received exact snapshot A options, not mutated GUI options
        entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        infer_a = next(e for e in entries if e["cmd"] == "infer" and e["job_id"] == job_a.id)
        assert infer_a["req"]["snapshot"]["model_options"] == {"chunk_preset": "small", "roformer_overlap": 2}
    finally:
        qm.stop()


def test_phase2_cancellation_race_and_stale_generation_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_script = _write_test_worker(tmp_path / "test_worker.py", _STANDARD_WORKER_BODY)
    marker_file = tmp_path / "marker.txt"
    monkeypatch.setenv("TEST_WORKER_MODE", "slow_on_first_gen")
    monkeypatch.setenv("TEST_MARKER_FILE", str(marker_file))

    audio_a = _make_dummy_audio(tmp_path / "track_a.wav", b"TRACK_A")
    audio_b = _make_dummy_audio(tmp_path / "track_b.wav", b"TRACK_B")
    out_dir = tmp_path / "out"

    qm = QueueManager(
        AppSettings(output_folder=str(out_dir)),
        lambda _j: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
    )
    try:
        spec = build_legacy_bs_roformer_spec("model-a")
        job_a = qm.add_job(str(audio_a), str(out_dir), "model-a", model_spec=spec)
        job_b = qm.add_job(str(audio_b), str(out_dir), "model-a", model_spec=spec)

        qm.start_processing()
        # Wait until gen 1 enters SEPARATING for Job A
        assert _wait_until(lambda: marker_file.exists() and job_a.phase == JobPhase.SEPARATING, timeout=10.0)
        assert qm.client.generation_id == 1

        # Cancel Job A -> must kill gen 1, check manifest (none), mark Job A CANCELLED, and advance to Job B on gen 2
        qm.cancel_current()

        assert job_a.phase == JobPhase.CANCELLED
        assert job_a.status == JobStatus.CANCELLED
        assert qm.client.generation_id >= 2

        # Inject stale late events from old generation_id=1 while/before Job B finishes
        qm._on_worker_event(
            WorkerEvent(
                event="progress",
                generation_id=1,
                req_id="stale-req",
                job_id=job_a.id,
                payload={"stage": "separating", "progress": 0.1, "text": "stale"},
            )
        )
        qm._on_worker_event(
            WorkerEvent(
                event="worker_stopped",
                generation_id=1,
                payload={"exit_code": 1, "unexpected": True},
            )
        )

        assert _wait_until(lambda: job_b.is_terminal, timeout=15.0)
        assert job_b.phase == JobPhase.FINISHED
        assert job_b.status == JobStatus.FINISHED
        assert job_b.result is not None
        assert job_a.phase == JobPhase.CANCELLED
    finally:
        qm.stop()


def test_phase2_recovery_commit_point_pre_and_post_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_script = _write_test_worker(tmp_path / "test_worker.py", _STANDARD_WORKER_BODY)
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = build_legacy_bs_roformer_spec("model-a")

    # 1) Create an active staging directory owned by a DIFFERENT live process holding OS lock
    other_staging = out_dir / ".staging-other-live-job"
    other_staging.mkdir()
    other_file = other_staging / "keep.txt"
    _ = other_file.write_text("active", encoding="utf-8")
    other_lock = out_dir / ".staging-other-live-job.lock"
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                f"import sys, time; from pathlib import Path; sys.path.insert(0, {str(get_src_dir())!r}); "
                "from app.inference.file_lock import ExclusiveFileLock; "
                f"l = ExclusiveFileLock(Path({str(other_lock)!r}), timeout_sec=2.0); l.acquire(); "
                "print('LOCKED', flush=True); time.sleep(30)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "LOCKED"

        # Case A: Worker crashes BEFORE commit point (staging dir created, no manifest in target_dir)
        monkeypatch.setenv("TEST_WORKER_MODE", "crash_before_commit")
        audio_pre = _make_dummy_audio(tmp_path / "pre.wav", b"PRE_COMMIT")
        qm_pre = QueueManager(
            AppSettings(output_folder=str(out_dir)),
            lambda _j: None,
            python_exe=Path(sys.executable),
            worker_script=worker_script,
        )
        try:
            phases_pre: list[JobPhase] = []
            orig_sched = qm_pre._schedule_ui_update  # pyright: ignore[reportPrivateUsage]

            def _track_pre(j: Job) -> None:
                if j.phase in (JobPhase.FINISHED, JobPhase.FAILED, JobPhase.CANCELLED):
                    phases_pre.append(j.phase)
                orig_sched(j)

            qm_pre._schedule_ui_update = _track_pre  # type: ignore[method-assign]
            job_pre = qm_pre.add_job(str(audio_pre), str(out_dir), "model-a", model_spec=spec)
            qm_pre.start_processing()
            assert _wait_until(lambda: job_pre.is_terminal, timeout=10.0)
            qm_pre.process_ui_events()

            assert job_pre.phase == JobPhase.FAILED
            assert phases_pre == [JobPhase.FAILED]
            assert job_pre.snapshot is not None
            assert not Path(job_pre.snapshot.output_policy.target_dir).exists()
            assert not (out_dir / f".staging-{job_pre.id}").exists()
            # Locked staging dir from other live process MUST NOT be removed
            assert other_staging.exists() and other_file.exists()
        finally:
            qm_pre.stop()
    finally:
        holder.kill()
        _ = holder.wait(timeout=5.0)

    # Now unlocked staging dir IS safely cleaned when unheld
    assert cleanup_orphan_staging(out_dir, job_id="other-live-job") == 1
    assert not other_staging.exists()

    # Case B: Worker commits target_dir/manifest.json and crashes BEFORE sending EXPORTING or response
    monkeypatch.setenv("TEST_WORKER_MODE", "crash_after_commit_no_export_event")
    audio_post = _make_dummy_audio(tmp_path / "post.wav", b"POST_COMMIT")
    qm_post = QueueManager(
        AppSettings(output_folder=str(out_dir)),
        lambda _j: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
    )
    try:
        phases_post: list[JobPhase] = []
        orig_sched_post = qm_post._schedule_ui_update  # pyright: ignore[reportPrivateUsage]

        def _track_post(j: Job) -> None:
            if j.phase in (JobPhase.FINISHED, JobPhase.FAILED, JobPhase.CANCELLED):
                phases_post.append(j.phase)
            orig_sched_post(j)

        qm_post._schedule_ui_update = _track_post  # type: ignore[method-assign]
        job_post = qm_post.add_job(str(audio_post), str(out_dir), "model-a", model_spec=spec)
        qm_post.start_processing()
        assert _wait_until(lambda: job_post.is_terminal, timeout=10.0)
        qm_post.process_ui_events()

        assert job_post.phase == JobPhase.FINISHED
        assert job_post.status == JobStatus.FINISHED
        assert job_post.result is not None
        assert job_post.result.job_id == job_post.id
        assert phases_post == [JobPhase.FINISHED]
    finally:
        qm_post.stop()

    # Case C: Worker commits manifest.json, pauses before reply, and cancel_current() arrives -> still FINISHED!
    marker_c = tmp_path / "committed_marker.txt"
    gate_c = tmp_path / "gate_c.txt"
    monkeypatch.setenv("TEST_WORKER_MODE", "pause_after_commit")
    monkeypatch.setenv("TEST_MARKER_FILE", str(marker_c))
    monkeypatch.setenv("TEST_GATE_FILE", str(gate_c))
    audio_cancel_post = _make_dummy_audio(tmp_path / "post_cancel.wav", b"POST_CANCEL")
    qm_cancel = QueueManager(
        AppSettings(output_folder=str(out_dir)),
        lambda _j: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
    )
    try:
        job_c = qm_cancel.add_job(str(audio_cancel_post), str(out_dir), "model-a", model_spec=spec)
        qm_cancel.start_processing()
        assert _wait_until(marker_c.exists, timeout=10.0)

        qm_cancel.cancel_current()
        assert job_c.phase == JobPhase.FINISHED
        assert job_c.status == JobStatus.FINISHED
        assert job_c.result is not None
    finally:
        _ = gate_c.write_text("go", encoding="utf-8")
        qm_cancel.stop()


def test_phase2_job_object_tree_kill_ready_failure_and_single_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_script = _write_test_worker(tmp_path / "test_worker.py", _STANDARD_WORKER_BODY)

    # 1) Grandchild process killed cleanly by Windows Job Object on WorkerClient.stop()
    marker = tmp_path / "grandchild_pid.txt"
    monkeypatch.setenv("TEST_WORKER_MODE", "spawn_grandchild")
    monkeypatch.setenv("TEST_MARKER_FILE", str(marker))
    client = WorkerClient(
        lambda _e: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
        src_dir=get_src_dir(),
    )
    assert client.start() is True
    assert _wait_until(marker.exists, timeout=5.0)
    grandchild_pid = int(marker.read_text(encoding="utf-8").strip())
    assert _is_pid_alive(grandchild_pid)

    # Send an in-flight infer that blocks? Even simpler: stop() triggers single callback check too
    client.stop(force=True)
    assert _wait_until(lambda: not _is_pid_alive(grandchild_pid), timeout=3.0)

    # 2) Single callback guarantee when stop() interrupts an active request
    monkeypatch.setenv("TEST_WORKER_MODE", "slow_on_first_gen")
    marker.unlink(missing_ok=True)
    client2 = WorkerClient(
        lambda _e: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
        src_dir=get_src_dir(),
    )
    assert client2.start() is True
    audio = _make_dummy_audio(tmp_path / "cb.wav", b"CB")
    snap = JobPreparationService().prepare_snapshot(
        input_file=audio,
        model_spec=build_legacy_bs_roformer_spec("model-a"),
        base_output_dir=tmp_path / "cb_out",
    )
    callbacks: list[str] = []
    cb_lock = threading.Lock()

    def _cb(resp: WorkerResponse) -> None:
        with cb_lock:
            callbacks.append(resp.status)

    _ = client2.send_command("infer", job_id=snap.job_id, snapshot=snap, callback=_cb)
    client2.stop(force=True)
    assert _wait_until(lambda: len(callbacks) >= 1, timeout=3.0)
    time.sleep(0.1)
    assert callbacks == ["worker_stopped"]

    # 3) READY handshake failure -> Job 1 FAILED (WORKER_START_FAILED), Job 2 stays PENDING (no restart loop)
    monkeypatch.setenv("TEST_WORKER_MODE", "exit_before_ready")
    monkeypatch.delenv("TEST_MARKER_FILE", raising=False)
    out_dir = tmp_path / "ready_fail_out"
    qm = QueueManager(
        AppSettings(output_folder=str(out_dir)),
        lambda _j: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
        startup_timeout_sec=1.0,
    )
    try:
        spec = build_legacy_bs_roformer_spec("model-a")
        j1 = qm.add_job(str(_make_dummy_audio(tmp_path / "r1.wav", b"R1")), str(out_dir), "model-a", model_spec=spec)
        j2 = qm.add_job(str(_make_dummy_audio(tmp_path / "r2.wav", b"R2")), str(out_dir), "model-a", model_spec=spec)
        qm.start_processing()
        assert _wait_until(lambda: j1.is_terminal, timeout=5.0)
        assert j1.phase == JobPhase.FAILED
        assert j1.error_detail is not None
        assert j1.error_detail.code == "WORKER_START_FAILED"
        assert j2.phase == JobPhase.PENDING
        assert qm.client.generation_id == 1
    finally:
        qm.stop()


def test_phase2_session_key_reuse_and_async_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_script = _write_test_worker(tmp_path / "test_worker.py", _STANDARD_WORKER_BODY)
    log_path = tmp_path / "reuse.log"
    monkeypatch.setenv("TEST_WORKER_MODE", "normal")
    monkeypatch.setenv("TEST_WORKER_LOG", str(log_path))

    out_dir = tmp_path / "out_reuse"
    spec = build_legacy_bs_roformer_spec("model-a")
    a1 = _make_dummy_audio(tmp_path / "u1.wav", b"U1")
    a2 = _make_dummy_audio(tmp_path / "u2.wav", b"U2")

    qm = QueueManager(
        AppSettings(output_folder=str(out_dir)),
        lambda _j: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
    )
    try:
        f1 = qm.enqueue_async(input_file=a1, model_spec=spec, base_output_dir=out_dir)
        f2 = qm.enqueue_async(input_file=a2, model_spec=spec, base_output_dir=out_dir)
        j1 = f1.result(timeout=5.0)
        j2 = f2.result(timeout=5.0)
        assert j1.snapshot is not None and j2.snapshot is not None

        qm.start_processing()
        assert _wait_until(lambda: j1.is_terminal and j2.is_terminal, timeout=15.0)
        assert j1.phase == JobPhase.FINISHED
        assert j2.phase == JobPhase.FINISHED

        # Worker stays alive on generation_id == 1 and reuses SessionKey (1 load, 2 infers)
        assert qm.client.is_alive
        assert qm.client.generation_id == 1
        assert qm.active_session_key is not None

        entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        cmds = [e["cmd"] for e in entries]
        assert cmds == ["load", "infer", "infer"]
    finally:
        qm.stop()


def test_phase2_cancel_all_clear_jobs_and_stop_drop_inflight_preparations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prep = JobPreparationService(max_workers=1)
    spec = build_legacy_bs_roformer_spec("model-a")
    out_dir = tmp_path / "out_prep_cancel"
    a1 = _make_dummy_audio(tmp_path / "p1.wav", b"P1")
    a2 = _make_dummy_audio(tmp_path / "p2.wav", b"P2")

    started_ev = threading.Event()
    release_ev = threading.Event()
    orig_prepare = prep.prepare_snapshot

    def _blocked_prepare(**kwargs: Any) -> Any:
        started_ev.set()
        _ = release_ev.wait(timeout=5.0)
        return orig_prepare(**kwargs)

    monkeypatch.setattr(prep, "prepare_snapshot", _blocked_prepare)

    # 1) cancel_all() drops running prep and cancels not-yet-started queued prep
    qm1 = QueueManager(AppSettings(output_folder=str(out_dir)), lambda _j: None, prep_service=prep)
    try:
        f1 = qm1.enqueue_async(input_file=a1, model_spec=spec, base_output_dir=out_dir)
        f2 = qm1.enqueue_async(input_file=a2, model_spec=spec, base_output_dir=out_dir)
        assert started_ev.wait(timeout=3.0)

        qm1.cancel_all()
        release_ev.set()

        with pytest.raises(concurrent.futures.CancelledError):
            _ = f1.result(timeout=3.0)
        with pytest.raises(concurrent.futures.CancelledError):
            _ = f2.result(timeout=3.0)
        assert qm1.jobs == []
        assert not qm1.has_pending_preparations()
    finally:
        qm1.stop()

    # 2) clear_jobs() also discards running background prep result
    started_ev.clear()
    release_ev.clear()
    qm2 = QueueManager(AppSettings(output_folder=str(out_dir)), lambda _j: None, prep_service=prep)
    try:
        f3 = qm2.enqueue_async(input_file=a1, model_spec=spec, base_output_dir=out_dir)
        assert started_ev.wait(timeout=3.0)
        qm2.clear_jobs()
        release_ev.set()
        with pytest.raises(concurrent.futures.CancelledError):
            _ = f3.result(timeout=3.0)
        assert qm2.jobs == []
    finally:
        qm2.stop()

    # 3) stop() discards inflight prep and forbids subsequent task additions
    started_ev.clear()
    release_ev.clear()
    qm3 = QueueManager(AppSettings(output_folder=str(out_dir)), lambda _j: None, prep_service=prep)
    f4 = qm3.enqueue_async(input_file=a1, model_spec=spec, base_output_dir=out_dir)
    assert started_ev.wait(timeout=3.0)
    qm3.stop()
    release_ev.set()
    with pytest.raises(concurrent.futures.CancelledError):
        _ = f4.result(timeout=3.0)
    assert qm3.jobs == []

    snap = orig_prepare(input_file=a1, model_spec=spec, base_output_dir=out_dir)
    with pytest.raises(RuntimeError):
        _ = qm3.enqueue_snapshot(snap)
    with pytest.raises(RuntimeError):
        _ = qm3.enqueue_async(input_file=a1, model_spec=spec, base_output_dir=out_dir)
    with pytest.raises(RuntimeError):
        _ = qm3.add_job(str(a1), str(out_dir), "model-a", model_spec=spec)
    prep.shutdown(wait=True)


def test_phase2_worker_client_and_queue_reject_job_id_and_model_metadata_mismatches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_script = _write_test_worker(tmp_path / "test_worker.py", _STANDARD_WORKER_BODY)
    spec = build_legacy_bs_roformer_spec("model-a")

    # 1) WorkerClient rejects response carrying a different job_id even with matching req_id
    monkeypatch.setenv("TEST_WORKER_MODE", "mismatch_job_id")
    client = WorkerClient(
        lambda _e: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
        src_dir=get_src_dir(),
    )
    try:
        assert client.start() is True
        resp_box: list[WorkerResponse] = []
        done = threading.Event()
        _ = client.send_command(
            "load",
            job_id="job-A",
            payload=LoadCommandPayload(
                model_spec=spec,
                device_policy=DevicePolicy(requested_device=InferenceDevice.CPU),
                artifact_policy=ArtifactPolicy(offline_mode=False),
                load_options={"precision": "fp32"},
            ),
            callback=lambda r: (resp_box.append(r), done.set()),
        )
        assert done.wait(timeout=5.0)
        assert len(resp_box) == 1
        assert resp_box[0].status == "error"
        assert resp_box[0].error is not None
        assert resp_box[0].error.code == "JOB_ID_MISMATCH"
    finally:
        client.stop()

    # 2) QueueManager rejects LoadResponseData with mismatched model_id and does NOT save SessionKey
    monkeypatch.setenv("TEST_WORKER_MODE", "mismatch_load_meta")
    out_dir = tmp_path / "out_meta"
    audio = _make_dummy_audio(tmp_path / "m.wav", b"META")
    qm = QueueManager(
        AppSettings(output_folder=str(out_dir)),
        lambda _j: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
    )
    try:
        job = qm.add_job(str(audio), str(out_dir), "model-a", model_spec=spec)
        qm.start_processing()
        assert _wait_until(lambda: job.is_terminal, timeout=10.0)
        assert job.phase == JobPhase.FAILED
        assert job.error_detail is not None
        assert job.error_detail.code == "LOAD_RESPONSE_MISMATCH"
        assert qm.active_session_key is None
    finally:
        qm.stop()


def test_phase2_queue_keeps_processing_when_job_a_finishes_while_job_b_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_script = _write_test_worker(tmp_path / "test_worker.py", _STANDARD_WORKER_BODY)
    monkeypatch.setenv("TEST_WORKER_MODE", "normal")
    out_dir = tmp_path / "out_slow_hash"
    spec = build_legacy_bs_roformer_spec("model-a")
    a1 = _make_dummy_audio(tmp_path / "fast.wav", b"FAST_TRACK")
    a2 = _make_dummy_audio(tmp_path / "slow_hash.wav", b"SLOW_HASH_TRACK")

    prep = JobPreparationService(max_workers=1)
    orig_prepare = prep.prepare_snapshot
    gate_b = threading.Event()
    b_entered = threading.Event()

    def _gated_prepare(**kwargs: Any) -> Any:
        if Path(str(kwargs["input_file"])) == a2:
            b_entered.set()
            _ = gate_b.wait(timeout=10.0)
        return orig_prepare(**kwargs)

    monkeypatch.setattr(prep, "prepare_snapshot", _gated_prepare)

    qm = QueueManager(
        AppSettings(output_folder=str(out_dir)),
        lambda _j: None,
        prep_service=prep,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
    )
    try:
        # Enqueue A synchronously (already Pending), while B stays blocked hashing in prep
        job_a = qm.add_job(str(a1), str(out_dir), "model-a", model_spec=spec)
        fut_b = qm.enqueue_async(input_file=a2, model_spec=spec, base_output_dir=out_dir)
        assert b_entered.wait(timeout=3.0)

        # User presses Start while A is Pending and B is still hashing
        qm.start_processing()
        assert _wait_until(lambda: job_a.phase == JobPhase.FINISHED and not qm.is_running, timeout=15.0)

        # Now B finishes hashing -> must automatically start and finish without another start_processing()
        gate_b.set()
        job_b = fut_b.result(timeout=5.0)
        assert _wait_until(lambda: job_b.phase == JobPhase.FINISHED, timeout=15.0)
        assert job_b.result is not None
    finally:
        gate_b.set()
        qm.stop()
        prep.shutdown(wait=True)


def test_phase2_explicit_cuda_device_reuses_session_key_single_load_two_infers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_script = _write_test_worker(tmp_path / "test_worker.py", _STANDARD_WORKER_BODY)
    log_path = tmp_path / "cuda_reuse.log"
    monkeypatch.setenv("TEST_WORKER_MODE", "simulate_cuda")
    monkeypatch.setenv("TEST_WORKER_LOG", str(log_path))

    out_dir = tmp_path / "out_cuda"
    spec = build_legacy_bs_roformer_spec("model-a")
    a1 = _make_dummy_audio(tmp_path / "c1.wav", b"CUDA1")
    a2 = _make_dummy_audio(tmp_path / "c2.wav", b"CUDA2")

    settings = AppSettings(output_folder=str(out_dir), device=InferenceDevice.CUDA.value)
    qm = QueueManager(
        settings,
        lambda _j: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
    )
    try:
        j1 = qm.add_job(str(a1), str(out_dir), "model-a", model_spec=spec)
        j2 = qm.add_job(str(a2), str(out_dir), "model-a", model_spec=spec)
        qm.start_processing()
        assert _wait_until(lambda: j1.is_terminal and j2.is_terminal, timeout=15.0)

        assert j1.phase == JobPhase.FINISHED
        assert j2.phase == JobPhase.FINISHED
        assert qm.active_session_key is not None
        assert qm.active_session_key.resolved_device == "cuda:0"
        assert qm.client.generation_id == 1

        entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        cmds = [e["cmd"] for e in entries]
        assert cmds == ["load", "infer", "infer"]
    finally:
        qm.stop()


def test_phase2_offline_mode_partial_cache_never_calls_downloader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    import urllib.request

    from app.inference.artifacts import ArtifactStore
    from app.models.contracts import (
        SCHEMA_VERSION,
        ArtifactSpec,
        AudioContractSpec,
        DeviceSupportSpec,
        IntegrityLevel,
        ModelPresetSpec,
        ModelSource,
        ModelSpec,
        ParameterFieldSpec,
    )

    ckpt_bytes = b"FAKE_CKPT_BYTES"
    ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()
    legacy_root = tmp_path / "legacy_cache"
    slug = "partial-cache-roformer"
    model_dir = legacy_root / slug
    model_dir.mkdir(parents=True, exist_ok=True)
    # Populate weights ONLY — config is intentionally missing (partial cache)
    _ = (model_dir / "model.ckpt").write_bytes(ckpt_bytes)

    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Downloader/network function must never be called when offline_mode=True")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    spec = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id=f"dynamic.pymss_engine.{slug}",
        revision="dynamic-1234abcd",
        name="Partial Cache RoFormer",
        architecture="bs_roformer",
        backend_id="pymss_engine",
        source=ModelSource.BACKEND_DYNAMIC,
        integrity_level=IntegrityLevel.SIZE_ONLY,
        stems=("vocals",),
        derived_outputs=(),
        audio_contract=AudioContractSpec(
            native_sample_rate=44100,
            canonical_channels=2,
            supported_channels=("mono", "stereo"),
            stereo_to_mono_policy="average",
            length_tolerance_samples=512,
        ),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema={
            "chunk_preset": ParameterFieldSpec(
                type="enum",
                unit="preset",
                default="auto",
                enum=("auto", "small", "medium", "big", "huge"),
            ),
            "roformer_overlap": ParameterFieldSpec(type="int", unit="steps", default=4, min=1, max=16),
        },
        presets=(
            ModelPresetSpec(id="balanced", label="Balanced", options={"chunk_preset": "auto", "roformer_overlap": 4}),
        ),
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename="model.ckpt",
                size_bytes=len(ckpt_bytes),
                sha256=ckpt_sha,
                provider="pymss_models",
                urls=("https://example.invalid/model.ckpt",),
                required=True,
            ),
            ArtifactSpec(
                role="config",
                filename="config.yaml",
                size_bytes=0,
                sha256=None,
                provider="pymss_models",
                urls=("https://example.invalid/config.yaml",),
                required=True,
            ),
        ),
        legacy_ids=(slug,),
    )
    req_env: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "req_id": "req-offline",
        "generation_id": 1,
        "command": "load",
        "job_id": "job-offline",
        "payload": LoadCommandPayload(
            model_spec=spec,
            device_policy=DevicePolicy(requested_device=InferenceDevice.CPU),
            artifact_policy=ArtifactPolicy(offline_mode=True),
            load_options={"precision": "fp32"},
        ).to_dict(),
    }

    fake_stdout = io.StringIO()
    fake_stderr = io.StringIO()
    store = ArtifactStore(
        managed_root=tmp_path / "managed_store",
        legacy_cache_dirs=(legacy_root,),
        downloader=_forbid_network,
    )
    session = SessionState(generation_id=1, artifact_store=store)
    pstream = ProgressStream(fake_stderr, fake_stdout, generation_id=1)
    _handle_load(req_env, fake_stdout, session, pstream)

    lines = [json.loads(line) for line in fake_stdout.getvalue().splitlines() if line.strip()]
    replies = [m for m in lines if "status" in m]
    assert len(replies) == 1
    assert replies[0]["status"] == "error"
    assert replies[0]["error"]["code"] == "ARTIFACT_OFFLINE_MISSING"
