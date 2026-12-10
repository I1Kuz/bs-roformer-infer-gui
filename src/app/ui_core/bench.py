"""Toolkit-independent Model Benchmark controller for WebView2 UI."""

from __future__ import annotations

import contextlib
import shutil
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, final

from app.audio_engine.contracts import build_session_from_manifest
from app.core.logging import get_logger
from app.core.validation import ContractValidationError
from app.inference.benchmark_runner import BenchmarkOutcome, BenchmarkQueue, BenchmarkRunner, BenchmarkTask
from app.inference.contracts import ArtifactPolicy, DevicePolicy
from app.inference.job_builder import build_raw_options_for_spec
from app.inference.protocol import InferenceDevice
from app.inference.queue_manager import QueueManager
from app.models.benchmarks import BenchmarkStore
from app.models.contracts import ModelSpec
from app.models.manager import ModelManager
from app.storage.settings import SettingsManager
from app.ui_core.errors import ControllerError, Emit
from app.ui_core.mixer import MixerController

logger = get_logger(__name__)

BenchmarkRunnerFactory = Callable[..., BenchmarkRunner]


def _default_benchmark_runner_factory(
    queue: BenchmarkQueue,
    store: BenchmarkStore | None,
    *,
    input_file: Path,
    warmup: bool,
    on_status: Callable[[int, int, str, str], None] | None,
    work_dir: Path | None,
    keep_outputs: bool,
) -> BenchmarkRunner:
    return BenchmarkRunner(
        queue,
        store,
        input_file=input_file,
        warmup=warmup,
        on_status=on_status,
        work_dir=work_dir,
        keep_outputs=keep_outputs,
    )


@final
class BenchController:
    """Thread-safe controller owning model benchmark runs, history, and A/B mixer launch."""

    def __init__(
        self,
        *,
        settings_manager: SettingsManager,
        model_manager: ModelManager,
        queue_manager: QueueManager,
        benchmark_store: BenchmarkStore,
        mixer_controller: MixerController,
        emit: Emit | None = None,
        runner_factory: BenchmarkRunnerFactory | None = None,
    ) -> None:
        self._lock: threading.RLock = threading.RLock()
        self.settings_manager: SettingsManager = settings_manager
        self.settings = settings_manager.settings
        self.model_manager: ModelManager = model_manager
        self.queue_manager: QueueManager = queue_manager
        self.store: BenchmarkStore = benchmark_store
        self.mixer_controller: MixerController = mixer_controller
        self._emit_fn: Emit | None = emit
        self._runner_factory: BenchmarkRunnerFactory = (
            runner_factory if runner_factory is not None else _default_benchmark_runner_factory
        )

        self._closing: bool = False
        self._running: bool = False
        self._runner: BenchmarkRunner | None = None
        self._thread: threading.Thread | None = None
        self._work_dir: Path | None = None

        self._input_file: str = ""
        self._warmup: bool = True
        self._keep_outputs: bool = False
        self._progress: dict[str, Any] | None = None
        self._outcomes: dict[str, BenchmarkOutcome] = {}
        self._outcome_order: list[str] = []
        self._error: str = ""

    def set_emitter(self, emit: Emit | None) -> None:
        self._emit_fn = emit

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        fn = self._emit_fn
        if fn is None:
            return
        try:
            fn(kind, payload)
        except Exception:
            logger.debug("Bench emit failed for %s", kind, exc_info=True)

    # ------------------------------------------------------------------
    # Serialization & State
    # ------------------------------------------------------------------

    @staticmethod
    def _outcome_to_dict(out: BenchmarkOutcome) -> dict[str, Any]:
        rec = out.record
        if rec is None:
            return {
                "model_id": out.model_id,
                "model_name": out.model_name,
                "status": "error",
                "error": out.error or "Failed",
                "device": "",
                "precision": "",
                "processing_time_sec": None,
                "rtf": None,
                "peak_vram_gb": None,
                "peak_ram_gb": None,
                "load_time_sec": None,
                "has_manifest": False,
            }
        rtf = rec.duration_sec / rec.processing_time_sec if rec.processing_time_sec > 0 else 0.0
        vram = rec.peak_vram_reserved_gb if rec.peak_vram_reserved_gb is not None else rec.peak_vram_gb
        has_manifest = bool(out.manifest_path and Path(out.manifest_path).is_file())
        return {
            "model_id": out.model_id,
            "model_name": out.model_name,
            "status": "ok",
            "error": "",
            "device": rec.device,
            "precision": rec.precision,
            "processing_time_sec": round(rec.processing_time_sec, 3),
            "rtf": round(rtf, 2),
            "peak_vram_gb": round(vram, 2) if rec.device.startswith("cuda") else None,
            "peak_ram_gb": round(rec.peak_ram_gb, 2) if rec.peak_ram_gb is not None else None,
            "load_time_sec": round(rec.load_time_sec, 2) if rec.load_time_sec is not None else None,
            "has_manifest": has_manifest,
        }

    def state(self) -> dict[str, Any]:
        with self._lock:
            models_out: list[dict[str, Any]] = []
            name_by_id: dict[str, str] = {}
            for meta in sorted(
                self.model_manager.get_all_models(), key=lambda m: (not m.installed, m.name.lower())
            ):
                name_by_id[meta.id] = meta.name
                models_out.append(
                    {
                        "id": meta.id,
                        "name": meta.name,
                        "architecture": meta.architecture,
                        "installed": bool(meta.installed),
                        "stems": list(meta.stems),
                    }
                )

            outcomes_out = [
                self._outcome_to_dict(self._outcomes[mid]) for mid in self._outcome_order if mid in self._outcomes
            ]

            history_out: list[dict[str, Any]] = []
            for rec in reversed(self.store.records()):
                rtf = rec.duration_sec / rec.processing_time_sec if rec.processing_time_sec > 0 else 0.0
                vram = rec.peak_vram_reserved_gb if rec.peak_vram_reserved_gb is not None else rec.peak_vram_gb
                mid = rec.model_id or ""
                history_out.append(
                    {
                        "model_id": mid,
                        "model_name": name_by_id.get(mid, mid),
                        "preset_id": rec.preset_id,
                        "device": rec.device,
                        "precision": rec.precision,
                        "duration_sec": round(rec.duration_sec, 2),
                        "processing_time_sec": round(rec.processing_time_sec, 3),
                        "rtf": round(rtf, 2),
                        "peak_vram_gb": round(vram, 2) if rec.device.startswith("cuda") else None,
                        "peak_ram_gb": round(rec.peak_ram_gb, 2) if rec.peak_ram_gb is not None else None,
                        "load_time_sec": round(rec.load_time_sec, 2) if rec.load_time_sec is not None else None,
                        "gpu_name": rec.gpu_name or "",
                        "created_at": rec.created_at,
                    }
                )

            return {
                "running": self._running,
                "input_file": self._input_file,
                "warmup": self._warmup,
                "keep_outputs": self._keep_outputs,
                "progress": dict(self._progress) if self._progress is not None else None,
                "error": self._error,
                "available_models": models_out,
                "outcomes": outcomes_out,
                "history": history_out[:100],
            }

    def set_input_file(self, path: str) -> dict[str, Any]:
        raw = str(path).strip()
        if not raw or not Path(raw).is_file():
            raise ControllerError("FILE_NOT_FOUND", f"Audio file not found: {raw}")
        with self._lock:
            self._input_file = raw
            snap = self.state()
        self._emit("bench", snap)
        return snap

    # ------------------------------------------------------------------
    # Execution, Cancel, A/B Launch
    # ------------------------------------------------------------------

    def _task_for_spec(self, spec: ModelSpec) -> BenchmarkTask:
        s = self.settings
        try:
            device = InferenceDevice(s.device)
        except ValueError:
            device = InferenceDevice.AUTO
        raw_opts = build_raw_options_for_spec(
            spec,
            chunk_size_preset=s.chunk_size_preset,
            overlap=s.overlap,
            tta=s.tta,
            batch_size=s.batch_size,
            overrides=s.arch_overrides.get(spec.architecture),
        )
        return BenchmarkTask(
            spec=spec,
            raw_options=raw_opts,
            device_policy=DevicePolicy(
                requested_device=device,
                vram_limit_gb=max(0.0, float(s.vram_limit)),
                precision=s.precision,
            ),
            artifact_policy=ArtifactPolicy(offline_mode=bool(s.offline_mode)),
        )

    def _cleanup_work_dir_locked(self) -> None:
        if self._work_dir is not None and self._work_dir.exists():
            shutil.rmtree(self._work_dir, ignore_errors=True)
        self._work_dir = None

    def run(
        self,
        model_ids: list[str],
        input_file: str | None = None,
        *,
        warmup: bool = True,
        keep_outputs: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(warmup, bool) or not isinstance(keep_outputs, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ControllerError("INVALID_SETTING", "warmup and keep_outputs must be booleans")

        chosen_path = (input_file if input_file is not None else self._input_file).strip()
        audio_path = Path(chosen_path)
        if not chosen_path or not audio_path.is_file():
            raise ControllerError("FILE_NOT_FOUND", f"Benchmark test audio not found: {chosen_path}")

        unique_ids = list(dict.fromkeys(mid.strip() for mid in model_ids if str(mid).strip()))
        if not unique_ids:
            raise ControllerError("EMPTY_MODELS", "Select at least one model to benchmark")

        tasks: list[BenchmarkTask] = []
        for mid in unique_ids:
            spec = self.model_manager.get_model_spec(mid)
            if spec is None:
                raise ControllerError("UNKNOWN_MODEL", f"Unknown model id: {mid!r}")
            tasks.append(self._task_for_spec(spec))

        with self._lock:
            if self._running:
                raise ControllerError("BENCH_RUNNING", "A benchmark run is already in progress")
            if self.queue_manager.is_running:
                raise ControllerError("QUEUE_BUSY", "Queue is currently running; wait before benchmarking")

            self._cleanup_work_dir_locked()
            work_dir = Path(tempfile.mkdtemp(prefix="bsr-bench-")) if keep_outputs else None
            self._work_dir = work_dir
            self._input_file = str(audio_path)
            self._warmup = warmup
            self._keep_outputs = keep_outputs
            self._running = True
            self._error = ""
            self._outcomes.clear()
            self._outcome_order = [t.spec.id for t in tasks]
            self._progress = {
                "index": 0,
                "total": len(tasks),
                "model_name": tasks[0].spec.name,
                "stage": "warmup" if warmup else "measure",
            }
            runner = self._runner_factory(
                cast_queue := self.queue_manager,  # pyright: ignore[reportArgumentType]
                self.store,
                input_file=audio_path,
                warmup=warmup,
                on_status=self._on_status,
                work_dir=work_dir,
                keep_outputs=keep_outputs,
            )
            _ = cast_queue
            self._runner = runner
            snap = self.state()

        self._emit("bench", snap)

        def _worker() -> None:
            results: list[BenchmarkOutcome] = []
            err_msg = ""
            try:
                results = runner.run(tasks)
            except Exception as exc:
                logger.warning("Benchmark execution error: %s", exc)
                err_msg = str(exc)

            with self._lock:
                if self._closing:
                    return
                for out in results:
                    self._outcomes[out.model_id] = out
                self._running = False
                self._progress = None
                self._error = err_msg
                done_snap = self.state()
            self._emit("bench", done_snap)
            if err_msg:
                self._emit("error", {"message": err_msg})

        t = threading.Thread(target=_worker, name="webui-benchmark", daemon=True)
        with self._lock:
            self._thread = t
        t.start()
        return snap

    def _on_status(self, idx: int, total: int, model_name: str, stage: str) -> None:
        with self._lock:
            if not self._running or self._closing:
                return
            self._progress = {
                "index": int(idx),
                "total": int(total),
                "model_name": str(model_name),
                "stage": str(stage),
            }
            snap = self.state()
        self._emit("bench", snap)

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            runner = self._runner
        if runner is not None:
            runner.cancel()
        with self._lock:
            snap = self.state()
        self._emit("bench", snap)
        return snap

    def open_outcome_in_mixer(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            out = self._outcomes.get(model_id)
            if out is None:
                raise ControllerError("OUTCOME_NOT_FOUND", f"No benchmark outcome for {model_id!r}")
            if not out.manifest_path or not Path(out.manifest_path).is_file():
                raise ControllerError(
                    "NO_MANIFEST",
                    "Benchmark outputs were not kept; enable 'Keep outputs for A/B listening' before running.",
                )
            manifest_path = Path(out.manifest_path)
            orig = Path(out.input_file) if out.input_file else None
        try:
            req = build_session_from_manifest(manifest_path, original_override=orig)
        except ContractValidationError as exc:
            raise ControllerError(exc.code, str(exc)) from exc
        except Exception as exc:
            raise ControllerError("INVALID_MANIFEST", str(exc)) from exc
        return self.mixer_controller.open_session(req, default_save_dir=str(manifest_path.parent))

    def clear_history(self) -> dict[str, Any]:
        self.store.clear()
        with self._lock:
            snap = self.state()
        self._emit("bench", snap)
        return snap

    def close(self) -> None:
        with self._lock:
            self._closing = True
            runner = self._runner
            running = self._running
            thread = self._thread
        if runner is not None and running:
            with contextlib.suppress(Exception):
                runner.cancel()
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
        with self._lock:
            self._cleanup_work_dir_locked()
