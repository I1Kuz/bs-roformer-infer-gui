"""Benchmark runner: pushes one job at a time through the regular QueueManager and records telemetry.

- SKIP_IF_COMPATIBLE is never used (always NEW_RUN_DIR) and outputs go to a throw-away temp directory.
- An optional warmup run per model absorbs loading/cudnn autotune; only the second run is measured.
- A failed model (e.g. CUDA OOM) is recorded as an error and the runner continues with the next one.
- Switching models makes the worker unload the previous adapter (gc + CUDA cache release) before loading.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, final

from app.core.logging import get_logger
from app.core.paths import run_external_python
from app.inference.contracts import (
    ArtifactPolicy,
    ConflictPolicy,
    DevicePolicy,
    ExportPolicy,
    JobRequestSnapshot,
    RuntimeTelemetry,
)
from app.inference.job import Job
from app.inference.job_builder import JobPreparationService, matching_preset_id
from app.models.benchmarks import BenchmarkStore
from app.models.contracts import BenchmarkRecord, ModelSpec

logger = get_logger(__name__)

APP_VERSION = "1.0.0"


class BenchmarkQueue(Protocol):
    def enqueue_snapshot(self, snapshot: JobRequestSnapshot) -> Job: ...

    def start_processing(self) -> None: ...

    def cancel_current(self) -> None: ...

    def remove_job(self, job_id: str) -> None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    spec: ModelSpec
    raw_options: Mapping[str, object]
    device_policy: DevicePolicy
    artifact_policy: ArtifactPolicy


@dataclass(frozen=True, slots=True)
class BenchmarkOutcome:
    model_id: str
    model_name: str
    record: BenchmarkRecord | None
    error: str | None
    manifest_path: str | None = None
    input_file: str | None = None


_DURATION_PROBE_SCRIPT = (
    "import json, sys, soundfile as sf; "
    "info = sf.info(sys.argv[1]); "
    "print(json.dumps(float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0))"
)


def _wav_duration_fallback(path: Path) -> float | None:
    if path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            return float(wf.getnframes()) / float(rate) if rate > 0 else 0.0
    except Exception:
        return None


def audio_duration_sec(path: Path, *, python_exe: Path | None = None) -> float:
    """Returns audio file duration in seconds, probing via external runtime or wave fallback in thin GUI builds."""
    try:
        import soundfile as sf
    except ModuleNotFoundError:
        proc = run_external_python(["-c", _DURATION_PROBE_SCRIPT, str(path)], python_exe=python_exe)
        if proc is not None and proc.returncode == 0 and proc.stdout.strip():
            return float(json.loads(proc.stdout.strip().splitlines()[-1]))
        wav_dur = _wav_duration_fallback(path)
        if wav_dur is not None:
            return wav_dur
        if proc is not None:
            err = proc.stderr.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"Runtime audio probe failed: {err}") from None
        raise RuntimeError("soundfile is not available in GUI and external Python runtime was not found") from None

    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0


@final
class BenchmarkRunner:
    def __init__(
        self,
        queue: BenchmarkQueue,
        store: BenchmarkStore | None,
        *,
        input_file: Path,
        prep_service: JobPreparationService | None = None,
        warmup: bool = True,
        on_status: Callable[[int, int, str, str], None] | None = None,
        poll_interval_sec: float = 0.2,
        job_timeout_sec: float = 3600.0,
        work_dir: Path | None = None,
        keep_outputs: bool = False,
    ) -> None:
        self.queue: BenchmarkQueue = queue
        self.store: BenchmarkStore | None = store
        self.input_file: Path = input_file
        self.prep: JobPreparationService = prep_service or JobPreparationService(max_workers=1)
        self._owns_prep: bool = prep_service is None
        self.warmup: bool = warmup
        self.on_status: Callable[[int, int, str, str], None] | None = on_status
        self.poll_interval_sec: float = poll_interval_sec
        self.job_timeout_sec: float = job_timeout_sec
        self._work_dir: Path | None = work_dir
        self._keep_outputs: bool = bool(keep_outputs)
        self._cancel: threading.Event = threading.Event()
        self._current_job_id: str | None = None

    def cancel(self) -> None:
        self._cancel.set()
        if self._current_job_id is not None:
            self.queue.cancel_current()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def _status(self, idx: int, total: int, model_name: str, stage: str) -> None:
        if self.on_status is not None:
            try:
                self.on_status(idx, total, model_name, stage)
            except Exception:
                logger.debug("Benchmark status callback failed", exc_info=True)

    def _run_job(self, task: BenchmarkTask, out_dir: Path) -> tuple[Job, float]:
        snapshot = self.prep.prepare_snapshot(
            input_file=self.input_file,
            model_spec=task.spec,
            raw_options=task.raw_options,
            device_policy=task.device_policy,
            artifact_policy=task.artifact_policy,
            export_policy=ExportPolicy(conflict_policy=ConflictPolicy.NEW_RUN_DIR),
            base_output_dir=out_dir,
        )
        job = self.queue.enqueue_snapshot(snapshot)
        self._current_job_id = job.id
        t0 = time.perf_counter()
        self.queue.start_processing()
        try:
            while not job.is_terminal:
                if time.perf_counter() - t0 > self.job_timeout_sec:
                    self.queue.cancel_current()
                    deadline = time.perf_counter() + 30.0
                    while not job.is_terminal and time.perf_counter() < deadline:
                        time.sleep(self.poll_interval_sec)
                    break
                time.sleep(self.poll_interval_sec)
        finally:
            self._current_job_id = None
            self.queue.remove_job(job.id)
        return job, time.perf_counter() - t0

    @staticmethod
    def _job_error(job: Job) -> str | None:
        if job.result is not None:
            return None
        if job.error_detail is not None:
            return f"{job.error_detail.code}: {job.error_detail.message}"
        return job.error or job.status.value

    def run(self, tasks: list[BenchmarkTask]) -> list[BenchmarkOutcome]:
        """Blocking; call from a background thread."""
        outcomes: list[BenchmarkOutcome] = []
        try:
            duration = audio_duration_sec(self.input_file)
        except Exception as exc:
            return [BenchmarkOutcome(t.spec.id, t.spec.name, None, f"INPUT_UNREADABLE: {exc}") for t in tasks]
        work_dir = self._work_dir or Path(tempfile.mkdtemp(prefix="bsr-benchmark-"))
        try:
            for idx, task in enumerate(tasks):
                if self._cancel.is_set():
                    break
                outcomes.append(self._run_task(idx, len(tasks), task, work_dir, duration))
        finally:
            if self._work_dir is None and not self._keep_outputs:
                shutil.rmtree(work_dir, ignore_errors=True)
            if self._owns_prep:
                self.prep.shutdown(wait=False)
        return outcomes

    def _run_task(self, idx: int, total: int, task: BenchmarkTask, work_dir: Path, duration: float) -> BenchmarkOutcome:
        spec = task.spec
        load_tel: RuntimeTelemetry | None = None
        try:
            if self.warmup:
                self._status(idx, total, spec.name, "warmup")
                warm_job, _ = self._run_job(task, work_dir / "warmup")
                err = self._job_error(warm_job)
                if err is not None:
                    return BenchmarkOutcome(spec.id, spec.name, None, err)
                load_tel = warm_job.load_telemetry
                if self._cancel.is_set():
                    return BenchmarkOutcome(spec.id, spec.name, None, "CANCELLED")
            self._status(idx, total, spec.name, "measure")
            job, wall = self._run_job(task, work_dir / "measure")
        except Exception as exc:
            logger.warning("Benchmark of %s failed: %s", spec.id, exc)
            return BenchmarkOutcome(spec.id, spec.name, None, str(exc))
        err = self._job_error(job)
        if err is not None or job.result is None:
            return BenchmarkOutcome(spec.id, spec.name, None, err or "NO_RESULT")
        tel = (job.result.telemetry or RuntimeTelemetry()).merged(job.load_telemetry or load_tel)
        record = self._make_record(task, job, tel, wall, duration)
        if self.store is not None:
            self.store.add(record)
        return BenchmarkOutcome(
            spec.id,
            spec.name,
            record,
            None,
            manifest_path=job.result.manifest_path if self._keep_outputs else None,
            input_file=str(self.input_file) if self._keep_outputs else None,
        )

    @staticmethod
    def _make_record(
        task: BenchmarkTask, job: Job, tel: RuntimeTelemetry, wall: float, duration: float
    ) -> BenchmarkRecord:
        assert job.result is not None and job.snapshot is not None
        opts = dict(job.snapshot.model_options)
        seg = opts.get("segment_sec")
        batch = opts.get("batch_size")
        resolved_prec = job.result.resolved_options.get("precision")
        precision = resolved_prec if isinstance(resolved_prec, str) else task.device_policy.precision
        processing = tel.processing_time_sec if tel.processing_time_sec else wall
        return BenchmarkRecord(
            preset_id=matching_preset_id(task.spec, opts) or "custom",
            device=job.result.resolved_device,
            precision=precision,
            duration_sec=max(duration, 1e-6),
            segment_sec=float(seg) if isinstance(seg, (int, float)) and not isinstance(seg, bool) and seg > 0 else None,
            batch_size=batch if isinstance(batch, int) and not isinstance(batch, bool) and batch >= 1 else 1,
            peak_vram_gb=tel.peak_vram_allocated_gb or 0.0,
            processing_time_sec=max(processing, 1e-6),
            model_id=task.spec.id,
            spec_digest=job.snapshot.spec_digest,
            gpu_name=tel.gpu_name,
            driver_version=tel.driver_version,
            torch_version=tel.torch_version,
            app_version=APP_VERSION,
            created_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            load_time_sec=tel.load_time_sec,
            peak_vram_reserved_gb=tel.peak_vram_reserved_gb,
            peak_ram_gb=tel.peak_ram_gb,
            options=opts,
        )
