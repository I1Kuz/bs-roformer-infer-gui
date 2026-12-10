from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.audio_lab.contracts import DspStepSpec
from app.audio_lab.runner import DspSubprocessResult
from app.core.paths import get_src_dir
from app.core.validation import ContractValidationError
from app.inference.chain_runner import (
    ChainExecutionError,
    ChainRunner,
    build_session_from_chain_result,
)
from app.inference.chains import (
    ChainSpec,
    DspStep,
    SeparateStep,
    load_builtin_chains,
    validate_chain_spec,
)
from app.inference.contracts import AudioExportFormat
from app.inference.job_builder import build_legacy_bs_roformer_spec
from app.inference.queue_manager import QueueManager
from app.models.contracts import ModelSpec
from app.models.manager import ModelManager, ModelMetadata
from app.storage.settings import AppSettings, SettingsManager


def _make_dummy_spec(model_id: str, *, stem: str = "vocals") -> ModelSpec:
    return build_legacy_bs_roformer_spec(
        model_id,
        ModelMetadata(id=model_id, name=model_id, category="test", stems=[stem], checkpoint="model.ckpt"),
    )


def _write_test_wav(path: Path, freq: float = 440.0) -> Path:
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / float(sr)
    sig = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype="FLOAT")
    return path


def _write_chain_test_worker(script_path: Path, event_log: Path) -> Path:
    src_dir = get_src_dir()
    code = f"""from __future__ import annotations
import argparse, json, os, shutil, sys, time
from datetime import UTC, datetime
from pathlib import Path
import numpy as np
import soundfile as sf

sys.path.insert(0, {str(src_dir)!r})

from app.inference.contracts import (
    PROTOCOL_VERSION,
    AudioExportFormat,
    ErrorDetail,
    ExportedFileInfo,
    InferDoneEventPayload,
    InferStartEventPayload,
    JobRequestSnapshot,
    JobResult,
    LoadCommandPayload,
    LoadResponseData,
    ModelLoadedEventPayload,
    ModelLoadingEventPayload,
    PublishManifest,
    ReadyEventPayload,
    compute_result_compat_digest,
    validate_ipc_envelope,
)

EVENT_LOG = Path({str(event_log)!r})

def log_event(kind: str, **kw: object) -> None:
    with EVENT_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"kind": kind, **kw}}) + "\\n")

def emit(obj: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(obj, allow_nan=False) + "\\n")
    sys.stdout.flush()

def emit_event(gen_id: int, req_id: str | None, job_id: str | None, event: str, payload: dict[str, object]) -> None:
    msg = {{"protocol_version": PROTOCOL_VERSION, "generation_id": gen_id, "req_id": req_id, "job_id": job_id, "event": event, "payload": payload}}
    validate_ipc_envelope(msg)
    emit(msg)

def reply(gen_id: int, req_id: str, response_for: str, job_id: str | None, status: str, data: object = None, error: ErrorDetail | None = None) -> None:
    msg = {{"protocol_version": PROTOCOL_VERSION, "req_id": req_id, "generation_id": gen_id, "response_for": response_for, "status": status, "job_id": job_id, "data": data, "error": error.to_dict() if error is not None else None}}
    validate_ipc_envelope(msg, expected_command=response_for)
    emit(msg)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--generation", type=int, default=0)
    args = parser.parse_args()
    gen_id = int(args.generation)
    emit_event(gen_id, None, None, "ready", ReadyEventPayload(available_backends=("pymss_engine",), unavailable_backends={{}}).to_dict())
    fail_model = os.environ.get("CHAIN_TEST_FAIL_MODEL", "")
    slow_model = os.environ.get("CHAIN_TEST_SLOW_MODEL", "")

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
        if cmd == "exit":
            reply(gen_id, req_id, "exit", None, "success", None)
            return
        if cmd == "load":
            pl = LoadCommandPayload.from_dict(req["payload"])
            log_event("load", model_id=pl.model_spec.id)
            emit_event(gen_id, req_id, job_id, "model_loading", ModelLoadingEventPayload(pl.model_spec.id, pl.model_spec.revision, pl.model_spec.backend_id).to_dict())
            emit_event(gen_id, req_id, job_id, "model_loaded", ModelLoadedEventPayload(pl.model_spec.id, pl.model_spec.revision, pl.model_spec.backend_id, "cpu", False).to_dict())
            reply(gen_id, req_id, "load", job_id, "success", LoadResponseData(pl.model_spec.id, pl.model_spec.revision, pl.model_spec.backend_id, "cpu", "1.0.0", False).to_dict())
            continue
        if cmd == "infer":
            snap = JobRequestSnapshot.from_dict(req["snapshot"])
            mid = snap.model_spec_snapshot.id
            log_event("infer", model_id=mid, input=Path(snap.input_file).name, format=snap.export_policy.format.value, sr_mode=snap.export_policy.sample_rate_mode.value)
            emit_event(gen_id, req_id, snap.job_id, "infer_start", InferStartEventPayload(snap.input_file, mid).to_dict())
            if slow_model and mid == slow_model:
                time.sleep(5.0)
            if fail_model and mid == fail_model:
                emit_event(gen_id, req_id, snap.job_id, "infer_done", InferDoneEventPayload(snap.input_file, "error").to_dict())
                reply(gen_id, req_id, "infer", snap.job_id, "error", None, ErrorDetail("STEP_EXPLODED", "Simulated step 2 failure", False))
                continue
            target_dir = Path(snap.output_policy.target_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            data, sr = sf.read(snap.input_file, dtype="float32", always_2d=True)
            chosen_stems = snap.export_stems if snap.export_stems is not None else snap.model_spec_snapshot.stems
            out_stem = chosen_stems[0] if chosen_stems else snap.model_spec_snapshot.stems[0]
            ext = ".flac" if snap.export_policy.format == AudioExportFormat.FLAC else ".wav"
            out_file = target_dir / f"{{snap.output_policy.safe_track_stem}}_{{out_stem}}{{ext}}"
            subtype = "FLOAT" if snap.export_policy.format == AudioExportFormat.WAV_32_FLOAT else ("PCM_24" if ext == ".wav" else None)
            sf.write(str(out_file), data * 0.9, sr, subtype=subtype) if subtype else sf.write(str(out_file), data * 0.9, sr)
            created = (ExportedFileInfo(stem=out_stem, kind="stem", path=str(out_file), format=snap.export_policy.format.value, sample_rate=sr, channels=2, duration_samples=int(data.shape[0]), peak=0.5, size_bytes=out_file.stat().st_size),)
            compat = compute_result_compat_digest(input_fingerprint=snap.input_fingerprint, model_id=mid, revision=snap.model_spec_snapshot.revision, spec_digest=snap.spec_digest, resolved_options=snap.model_options, resolved_device="cpu", precision="fp32", seed=None, derived_outputs_enabled=snap.derived_outputs_enabled, export_policy=snap.export_policy, backend_runtime_version="1.0.0", export_stems=snap.export_stems)
            manifest_path = target_dir / "manifest.json"
            manifest = PublishManifest(schema_version=1, job_id=snap.job_id, committed_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"), request_digest=snap.request_digest, result_compat_digest=compat, spec_digest=snap.spec_digest, model_id=mid, revision=snap.model_spec_snapshot.revision, resolved_device="cpu", resolved_options=snap.model_options, input_fingerprint=snap.input_fingerprint, source_sample_rate=sr, processing_sample_rate=sr, export_sample_rate=sr, attenuation_factor=1.0, created_files=created, warnings=())
            manifest_path.write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
            result = JobResult(job_id=snap.job_id, status="Finished", output_dir=str(target_dir), manifest_path=str(manifest_path), resolved_device="cpu", resolved_options=snap.model_options, source_sample_rate=sr, processing_sample_rate=sr, export_sample_rate=sr, attenuation_factor=1.0, skipped_existing=False, reused_from_job_id=None, created_files=created, existing_files=(), warnings=())
            emit_event(gen_id, req_id, snap.job_id, "infer_done", InferDoneEventPayload(snap.input_file, "success").to_dict())
            reply(gen_id, req_id, "infer", snap.job_id, "success", result.to_dict())
            continue

if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        log_event("crash", tb=traceback.format_exc())
        raise
"""
    _ = script_path.write_text(code, encoding="utf-8")
    return script_path


def test_builtin_chains_load_and_static_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    presets = load_builtin_chains()
    assert len(presets) == 8
    assert all(p.keep_intermediate is False and p.batch_by_stage is True for p in presets)

    mgr = ModelManager()
    for chain in presets:
        rep = validate_chain_spec(chain, mgr, offline_mode=False)
        assert rep.errors == (), f"Preset {chain.id} has static errors: {rep.errors}"
        offline_rep = validate_chain_spec(chain, mgr, offline_mode=True)
        if any(isinstance(st, SeparateStep) for st in chain.steps):
            assert len(rep.missing_model_ids) >= 1
            assert not offline_rep.valid
        else:  # DSP-only mastering presets need no downloads and work offline
            assert rep.missing_model_ids == () and offline_rep.valid

    # Invalid step construction / validation catches.
    with pytest.raises(ContractValidationError):
        ChainSpec(id="bad", name="Bad", steps=())
    with pytest.raises(ContractValidationError):
        ChainSpec(
            id="dup",
            name="Dup",
            steps=(
                DspStep("s1", DspStepSpec("highpass", {"cutoff_hz": 50.0})),
                DspStep("s1", DspStepSpec("loudness_normalize", {"target_lufs": -14.0})),
            ),
        )

    bad_chain = ChainSpec(
        id="bad_stem",
        name="Bad Stem",
        steps=(
            SeparateStep(
                "s1",
                "dynamic.pymss_engine.bs_roformer.model_bs_roformer_ep_317_sdr_12.9755",
                "nonexistent_stem",
            ),
        ),
    )
    bad_rep = validate_chain_spec(bad_chain, mgr, offline_mode=False)
    assert not bad_rep.valid and bad_rep.errors


def test_settings_user_chains_sanitization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    valid_chain = ChainSpec(
        id="my_vocal",
        name="My Vocal",
        steps=(DspStep("hp", DspStepSpec("highpass", {"cutoff_hz": 60.0})),),
    )
    sm = SettingsManager()
    assert sm.settings.lab_batch_by_stage is True
    assert sm.settings.lab_keep_intermediate is False
    # Inject valid + invalid + duplicate chains into settings JSON.
    sm.settings.user_chains = [valid_chain.to_dict(), {"bad": "data"}, valid_chain.to_dict()]  # type: ignore[list-item]
    sm.save()

    reloaded = SettingsManager()
    assert len(reloaded.settings.user_chains) == 1
    assert ChainSpec.from_dict(reloaded.settings.user_chains[0]).id == "my_vocal"


def test_chain_runner_stage_by_stage_cleanup_error_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    track_a = _write_test_wav(tmp_path / "in" / "track_a.wav", freq=440.0)
    track_b = _write_test_wav(tmp_path / "in" / "track_b.wav", freq=550.0)

    mgr = ModelManager(include_pymss_catalog=False)
    spec_ids: dict[str, str] = {}
    for mid, stem in (("step1", "vocals"), ("step2", "dry")):
        spec = _make_dummy_spec(mid, stem=stem)
        spec_ids[mid] = spec.id
        mgr.specs[spec.id] = spec
        from app.models.manager import _metadata_for_spec  # type: ignore[attr-defined]

        mgr.models[spec.id] = _metadata_for_spec(spec)
        mgr.models[spec.id].installed = True
    m1_id, m2_id = spec_ids["step1"], spec_ids["step2"]

    event_log = tmp_path / "worker_events.jsonl"
    worker_script = _write_chain_test_worker(tmp_path / "chain_worker.py", event_log)
    settings = AppSettings(device="cpu", offline_mode=False)

    qm = QueueManager(
        settings,
        lambda _job: None,
        python_exe=Path(sys.executable),
        worker_script=worker_script,
        src_dir=get_src_dir(),
        startup_timeout_sec=10.0,
    )
    try:
        dsp_calls: list[tuple[str, str, str]] = []

        def _fake_dsp(
            in_path: Path,
            steps: Sequence[DspStepSpec],
            out_path: Path,
            fmt: AudioExportFormat,
            cancel_ev: threading.Event | None,
        ) -> DspSubprocessResult:
            dsp_calls.append((in_path.name, steps[0].operation, fmt.value))
            data, sr = sf.read(str(in_path), dtype="float32", always_2d=True)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), data * 0.95, sr, subtype="FLOAT")
            return DspSubprocessResult(out_path, sr, 0.5, -6.0, -6.0, -14.0, len(steps))

        runner = ChainRunner(queue_manager=qm, model_manager=mgr, settings=settings, dsp_runner=_fake_dsp)
        chain = ChainSpec(
            id="s_d_s",
            name="Separate DSP Separate",
            keep_intermediate=False,
            batch_by_stage=True,
            export_format=AudioExportFormat.FLAC,
            steps=(
                SeparateStep("s1", m1_id, "vocals"),
                DspStep("d1", DspStepSpec("highpass", {"cutoff_hz": 50.0})),
                SeparateStep("s2", m2_id, "dry"),
            ),
        )

        out_dir = tmp_path / "out_batch"
        res = runner.run_chain(chain, [track_a, track_b], out_dir)
        assert len(res.track_results) == 2
        for tr in res.track_results:
            assert tr.final_output.is_file() and tr.final_output.suffix == ".flac"
            assert tr.manifest_path.is_file()
            assert tr.intermediate_files == ()
        # Staging wiped completely when keep_intermediate=False.
        assert not (out_dir / ".chain_staging").exists()

        # Verify Stage-by-Stage: model.step1 loaded ONCE for both A and B before model.step2 loaded!
        worker_events = [json.loads(line) for line in event_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        loads = [ev["model_id"] for ev in worker_events if ev["kind"] == "load"]
        assert loads == [m1_id, m2_id]
        infers = [(ev["model_id"], ev["format"], ev["sr_mode"]) for ev in worker_events if ev["kind"] == "infer"]
        assert infers[:2] == [
            (m1_id, AudioExportFormat.WAV_32_FLOAT.value, "model_native"),
            (m1_id, AudioExportFormat.WAV_32_FLOAT.value, "model_native"),
        ]
        assert infers[2:] == [
            (m2_id, AudioExportFormat.FLAC.value, "source"),
            (m2_id, AudioExportFormat.FLAC.value, "source"),
        ]
        assert all(fmt == AudioExportFormat.WAV_32_FLOAT.value for _name, _op, fmt in dsp_calls)

        # Keep intermediates = True -> preserved + muted in A/B mixer session.
        kept_chain = ChainSpec(
            id="kept",
            name="Kept Intermediates",
            keep_intermediate=True,
            batch_by_stage=False,
            export_format=AudioExportFormat.WAV_24,
            steps=chain.steps,
        )
        kept_out = tmp_path / "out_kept"
        kept_res = runner.run_chain(kept_chain, [track_a], kept_out)
        tr0 = kept_res.track_results[0]
        assert len(tr0.intermediate_files) == 2
        assert all(p.is_file() for _lbl, p in tr0.intermediate_files)
        assert not (kept_out / ".chain_staging").exists()
        sess = build_session_from_chain_result(tr0, chain_name=kept_chain.name)
        assert [t.kind for t in sess.tracks] == ["original", "stem", "stem", "stem"]
        assert [t.mute for t in sess.tracks] == [False, False, True, True]

        # Mid-chain error rollback on step 2 -> staging cleaned, no partial final output.
        monkeypatch.setenv("CHAIN_TEST_FAIL_MODEL", m2_id)
        qm.client.stop(force=True)
        err_out = tmp_path / "out_err"
        with pytest.raises(ChainExecutionError) as err_exc:
            runner.run_chain(chain, [track_a], err_out)
        assert err_exc.value.code == "STEP_FAILED"
        assert not (err_out / ".chain_staging").exists()
        assert not list(err_out.glob("*__s_d_s*"))
        monkeypatch.delenv("CHAIN_TEST_FAIL_MODEL")

        # Mid-chain cancel cleans staging and raises CANCELLED.
        monkeypatch.setenv("CHAIN_TEST_SLOW_MODEL", m1_id)
        qm.client.stop(force=True)
        cancel_ev = threading.Event()
        cancel_out = tmp_path / "out_cancel"

        def _trigger_cancel() -> None:
            time.sleep(0.35)
            cancel_ev.set()

        threading.Thread(target=_trigger_cancel, daemon=True).start()
        with pytest.raises(ChainExecutionError) as c_exc:
            runner.run_chain(chain, [track_a], cancel_out, cancel_event=cancel_ev)
        assert c_exc.value.code == "CANCELLED"
        assert not (cancel_out / ".chain_staging").exists()
    finally:
        qm.stop()
