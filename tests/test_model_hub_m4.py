"""M4: worker telemetry contracts, benchmark records/store, benchmark runner via a queue."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from app.core.validation import ContractValidationError
from app.inference.adapters import RawSeparationOutput
from app.inference.audio_pipeline import AudioPipeline
from app.inference.benchmark_runner import BenchmarkRunner, BenchmarkTask
from app.inference.contracts import (
    ArtifactPolicy,
    ConflictPolicy,
    DevicePolicy,
    ErrorDetail,
    ExportedFileInfo,
    InferenceDevice,
    JobPhase,
    JobRequestSnapshot,
    JobResult,
    LoadResponseData,
    RuntimeTelemetry,
)
from app.inference.job import Job
from app.inference.options import RoFormerOptions
from app.inference.telemetry import TelemetryProbe, process_peak_ram_gb
from app.models.benchmarks import BenchmarkStore
from app.models.contracts import BenchmarkRecord
from tests.test_phase3_adapter_and_pipeline import _DeterministicMockAdapter, _make_roformer_spec

# --- telemetry contracts --------------------------------------------------------------------------


def test_runtime_telemetry_roundtrip_merge_and_validation() -> None:
    tel = RuntimeTelemetry(processing_time_sec=2.5, peak_vram_reserved_gb=3.0, gpu_name="RTX")
    assert RuntimeTelemetry.from_dict(tel.to_dict()) == tel
    assert "load_time_sec" not in tel.to_dict()
    merged = tel.merged(RuntimeTelemetry(load_time_sec=4.0, gpu_name="other"))
    assert merged.load_time_sec == 4.0 and merged.gpu_name == "RTX"
    with pytest.raises(ContractValidationError):
        _ = RuntimeTelemetry(peak_ram_gb=-1.0)
    with pytest.raises(ContractValidationError):
        _ = RuntimeTelemetry.from_dict({"unknown": 1})


def test_load_response_telemetry_is_optional_on_the_wire() -> None:
    base = LoadResponseData(
        model_id="demucs.htdemucs",
        revision="1.0.0",
        backend_id="demucs_infer",
        resolved_device="cpu",
        backend_runtime_version="4.0",
        cache_hit=False,
    )
    assert "telemetry" not in base.to_dict()
    with_tel = replace(base, telemetry=RuntimeTelemetry(load_time_sec=1.25, torch_version="2.6"))
    restored = LoadResponseData.from_dict(with_tel.to_dict())
    assert restored.telemetry is not None and restored.telemetry.load_time_sec == 1.25


def test_telemetry_probe_cpu() -> None:
    probe = TelemetryProbe("cpu")
    probe.start()
    tel = probe.finish_infer()
    assert tel.processing_time_sec is not None and tel.processing_time_sec >= 0.0
    assert tel.peak_vram_allocated_gb is None and tel.gpu_name is None
    ram = process_peak_ram_gb()
    assert ram is None or ram > 0.0


# --- benchmark record / store ---------------------------------------------------------------------


_LEGACY_RECORD: dict[str, object] = {
    "preset_id": "balanced",
    "device": "cuda:0",
    "precision": "fp16",
    "duration_sec": 30.0,
    "segment_sec": None,
    "batch_size": 1,
    "peak_vram_gb": 2.5,
    "processing_time_sec": 10.0,
}


def test_benchmark_record_legacy_form_unchanged_and_extended_roundtrip() -> None:
    legacy = BenchmarkRecord.from_dict(dict(_LEGACY_RECORD))
    assert legacy.to_dict() == _LEGACY_RECORD
    ext = BenchmarkRecord.from_dict(
        {
            **_LEGACY_RECORD,
            "model_id": "m1",
            "spec_digest": "d" * 64,
            "gpu_name": "RTX 3060",
            "load_time_sec": 3.0,
            "peak_vram_reserved_gb": 3.1,
            "peak_ram_gb": 1.2,
            "options": {"batch_size": 1, "tta": False, "seed": None},
        }
    )
    assert BenchmarkRecord.from_dict(ext.to_dict()) == ext
    with pytest.raises(ContractValidationError):
        _ = BenchmarkRecord.from_dict({**_LEGACY_RECORD, "peak_ram_gb": -2.0})


def _rec(model_id: str, vram: float, *, device: str = "cuda:0", digest: str = "a", gpu: str = "G1") -> BenchmarkRecord:
    return BenchmarkRecord(
        preset_id="custom",
        device=device,
        precision="fp16",
        duration_sec=10.0,
        segment_sec=None,
        batch_size=1,
        peak_vram_gb=vram - 0.5,
        processing_time_sec=2.0,
        model_id=model_id,
        spec_digest=digest,
        gpu_name=gpu,
        peak_vram_reserved_gb=vram,
    )


def test_benchmark_store_persistence_and_measured_vram(tmp_path: Path) -> None:
    path = tmp_path / "benchmarks.json"
    store = BenchmarkStore(path)
    store.add(_rec("m1", 3.0))
    store.add(_rec("m1", 4.0))
    store.add(_rec("m1", 9.0, digest="old"))
    store.add(_rec("m1", 8.0, gpu="G2"))
    store.add(_rec("m1", 7.0, device="cpu"))
    reloaded = BenchmarkStore(path)
    assert len(reloaded.records("m1")) == 5
    assert reloaded.measured_vram_gb("m1", spec_digest="a", gpu_name="G1") == 4.0
    assert reloaded.measured_vram_gb("m2") is None

    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["records"].append({"garbage": True})
    _ = path.write_text(json.dumps(raw), encoding="utf-8")
    assert len(BenchmarkStore(path).records()) == 5
    _ = path.write_text("{not json", encoding="utf-8")
    assert BenchmarkStore(path).records() == []


# --- runner ---------------------------------------------------------------------------------------


class _FakeQueue:
    """Processes each job synchronously through the real AudioPipeline with a mock adapter."""

    def __init__(self, fail_model_ids: set[str]) -> None:
        self.fail_model_ids = fail_model_ids
        self.jobs: list[Job] = []
        self.snapshots: list[JobRequestSnapshot] = []
        self.removed: list[str] = []
        self._pending: Job | None = None

    def enqueue_snapshot(self, snapshot: JobRequestSnapshot) -> Job:
        job = Job(
            id=snapshot.job_id,
            input_file=snapshot.input_file,
            output_dir=snapshot.output_policy.target_dir,
            model_id=snapshot.model_spec_snapshot.id,
            snapshot=snapshot,
        )
        self.jobs.append(job)
        self.snapshots.append(snapshot)
        self._pending = job
        return job

    def start_processing(self) -> None:
        job = self._pending
        assert job is not None and job.snapshot is not None
        self._pending = None
        snap = job.snapshot
        if snap.model_spec_snapshot.id in self.fail_model_ids:
            job.error_detail = ErrorDetail(code="CUDA_OOM", message="out of memory", recoverable=True)
            job.set_phase(JobPhase.FAILED)
            return
        stems = {"vocals": np.full((4, 2), 0.1, dtype=np.float32)}
        adapter = _DeterministicMockAdapter(lambda _a, sr: RawSeparationOutput(stems=stems, actual_sample_rate=sr))
        result: JobResult = AudioPipeline().run(
            snapshot=snap,
            adapter=adapter,
            typed_options=RoFormerOptions(chunk_preset="big", roformer_overlap=2),
            resolved_options={"chunk_preset": "big", "roformer_overlap": 2, "precision": "fp16"},
            resolved_device="cuda:0",
            precision="fp16",
            seed=None,
            backend_runtime_version="1",
            progress_cb=lambda _s, _p, _t: None,
        )
        job.result = replace(
            result,
            telemetry=RuntimeTelemetry(
                processing_time_sec=0.5, peak_vram_allocated_gb=1.5, peak_vram_reserved_gb=2.0, gpu_name="G1"
            ),
        )
        if len([j for j in self.jobs if j.model_id == job.model_id]) == 1:
            job.load_telemetry = RuntimeTelemetry(load_time_sec=3.0)
        job.set_phase(JobPhase.FINISHED)

    def cancel_current(self) -> None:
        pass

    def remove_job(self, job_id: str) -> None:
        self.removed.append(job_id)


def test_benchmark_runner_warmup_measure_oom_tolerant(tmp_path: Path) -> None:
    inp = tmp_path / "test.wav"
    sf.write(inp, np.zeros((4, 2), dtype=np.float32), 44100, subtype="FLOAT")
    ok_spec = _make_roformer_spec(spec_id="bs_roformer.bench_ok")
    oom_spec = _make_roformer_spec(spec_id="bs_roformer.bench_oom")
    after_spec = _make_roformer_spec(spec_id="bs_roformer.bench_after")
    policy = DevicePolicy(requested_device=InferenceDevice.CUDA, precision="fp16")
    tasks = [
        BenchmarkTask(s, {"chunk_preset": "big", "roformer_overlap": 2}, policy, ArtifactPolicy(offline_mode=True))
        for s in (ok_spec, oom_spec, after_spec)
    ]
    fake = _FakeQueue({oom_spec.id})
    store = BenchmarkStore(tmp_path / "bench.json")
    statuses: list[tuple[int, str]] = []
    work = tmp_path / "work"
    runner = BenchmarkRunner(
        fake,
        store,
        input_file=inp,
        poll_interval_sec=0.001,
        on_status=lambda i, _n, _name, stage: statuses.append((i, stage)),
        work_dir=work,
    )
    outcomes = runner.run(tasks)

    assert [o.model_id for o in outcomes] == [ok_spec.id, oom_spec.id, after_spec.id]
    assert outcomes[1].record is None and outcomes[1].error is not None and "CUDA_OOM" in outcomes[1].error
    ok = outcomes[0].record
    assert ok is not None and outcomes[2].record is not None
    assert ok.processing_time_sec == 0.5 and ok.peak_vram_reserved_gb == 2.0 and ok.load_time_sec == 3.0
    assert ok.precision == "fp16" and ok.device == "cuda:0" and ok.spec_digest == ok_spec.spec_digest()
    # warmup + measure for successful models, warmup only for the OOM one
    assert len(fake.snapshots) == 5
    assert all(s.export_policy.conflict_policy == ConflictPolicy.NEW_RUN_DIR for s in fake.snapshots)
    assert set(fake.removed) == {j.id for j in fake.jobs}
    assert statuses[:2] == [(0, "warmup"), (0, "measure")]
    assert store.measured_vram_gb(ok_spec.id, spec_digest=ok_spec.spec_digest(), gpu_name="G1") == 2.0


def test_benchmark_runner_uses_temp_dir_and_cleans_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inp = tmp_path / "test.wav"
    sf.write(inp, np.zeros((4, 2), dtype=np.float32), 44100, subtype="FLOAT")
    created: list[Path] = []
    import tempfile

    real_mkdtemp = tempfile.mkdtemp

    def _mk(*args: Any, **kwargs: Any) -> str:
        path = real_mkdtemp(*args, dir=str(tmp_path), **{k: v for k, v in kwargs.items() if k != "dir"})
        created.append(Path(path))
        return path

    monkeypatch.setattr(tempfile, "mkdtemp", _mk)
    spec = _make_roformer_spec(spec_id="bs_roformer.bench_tmp")
    task = BenchmarkTask(
        spec,
        {"chunk_preset": "big", "roformer_overlap": 2},
        DevicePolicy(requested_device=InferenceDevice.CUDA),
        ArtifactPolicy(offline_mode=True),
    )
    outcomes = BenchmarkRunner(_FakeQueue(set()), None, input_file=inp, warmup=False, poll_interval_sec=0.001).run(
        [task]
    )
    assert outcomes[0].record is not None
    assert created and not created[0].exists()


def test_audio_duration_thin_gui_without_soundfile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Thin frozen GUI omits soundfile: probes external runtime (e.g. FLOAT WAV) or falls back to stdlib wave."""
    import builtins
    import sys
    import wave

    from app.inference.benchmark_runner import audio_duration_sec

    float_wav = tmp_path / "float.wav"
    sf.write(float_wav, np.zeros((22050, 2), dtype=np.float32), 44100, subtype="FLOAT")

    pcm_wav = tmp_path / "pcm.wav"
    with wave.open(str(pcm_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00" * 22050 * 2)

    flac = tmp_path / "sample.flac"
    sf.write(flac, np.zeros((44100, 2), dtype=np.float32), 44100)

    real_import = builtins.__import__

    def _no_soundfile(name: str, *a: Any, **kw: Any) -> Any:
        if name == "soundfile" or name.startswith("soundfile."):
            raise ModuleNotFoundError("No module named 'soundfile'")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _no_soundfile)

    # With external runtime: reads float WAV and FLAC via runtime subprocess.
    assert audio_duration_sec(float_wav, python_exe=Path(sys.executable)) == pytest.approx(0.5, abs=1e-4)
    assert audio_duration_sec(flac, python_exe=Path(sys.executable)) == pytest.approx(1.0, abs=1e-4)

    # Without external runtime: PCM WAV falls back to wave; non-PCM raises a clear error.
    missing_py = tmp_path / "missing_python.exe"
    assert audio_duration_sec(pcm_wav, python_exe=missing_py) == pytest.approx(0.5, abs=1e-4)
    with pytest.raises(RuntimeError, match="external Python runtime"):
        _ = audio_duration_sec(flac, python_exe=missing_py)

    # Runner executes the worker step externally while GUI has no soundfile.
    spec = _make_roformer_spec(spec_id="bs_roformer.bench_thin_gui")
    task = BenchmarkTask(
        spec,
        {"chunk_preset": "big", "roformer_overlap": 2},
        DevicePolicy(requested_device=InferenceDevice.CUDA),
        ArtifactPolicy(offline_mode=True),
    )

    class _WorkerBackedQueue:
        def __init__(self) -> None:
            self._job: Job | None = None

        def enqueue_snapshot(self, snapshot: JobRequestSnapshot) -> Job:
            job = Job(
                id=snapshot.job_id,
                input_file=snapshot.input_file,
                output_dir=snapshot.output_policy.target_dir,
                model_id=snapshot.model_spec_snapshot.id,
                snapshot=snapshot,
            )
            self._job = job
            return job

        def start_processing(self) -> None:
            assert self._job is not None
            self._job.result = JobResult(
                job_id=self._job.id,
                status="Finished",
                output_dir=self._job.output_dir,
                manifest_path=str(Path(self._job.output_dir) / "manifest.json"),
                resolved_device="cuda:0",
                resolved_options={"chunk_preset": "big", "roformer_overlap": 2, "precision": "fp16"},
                source_sample_rate=44100,
                processing_sample_rate=44100,
                export_sample_rate=44100,
                attenuation_factor=1.0,
                skipped_existing=False,
                reused_from_job_id=None,
                created_files=(
                    ExportedFileInfo(
                        stem="vocals",
                        kind="stem",
                        path=str(Path(self._job.output_dir) / "vocals.wav"),
                        format="wav",
                        sample_rate=44100,
                        channels=2,
                        duration_samples=22050,
                        peak=0.1,
                        size_bytes=128,
                    ),
                ),
                existing_files=(),
                telemetry=RuntimeTelemetry(processing_time_sec=0.25, peak_vram_reserved_gb=1.5, gpu_name="G1"),
            )
            self._job.set_phase(JobPhase.FINISHED)

        def cancel_current(self) -> None:
            pass

        def remove_job(self, _job_id: str) -> None:
            pass

    outcomes = BenchmarkRunner(
        _WorkerBackedQueue(), None, input_file=pcm_wav, warmup=False, poll_interval_sec=0.001
    ).run([task])
    assert outcomes[0].record is not None and outcomes[0].record.duration_sec == pytest.approx(0.5, abs=1e-4)
