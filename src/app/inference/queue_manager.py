from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from typing import cast, final

from app.core.i18n import get_translations
from app.core.logging import get_logger
from app.inference.contracts import (
    ArtifactPolicy,
    AudioExportFormat,
    ClippingPolicy,
    ConflictPolicy,
    DevicePolicy,
    ErrorDetail,
    ExportPolicy,
    InferenceDevice,
    JobPhase,
    JobRequestSnapshot,
    JobResult,
    LoadCommandPayload,
    LoadResponseData,
    SampleRateMode,
    SessionKey,
)
from app.inference.engine import WorkerClient, WorkerEvent, WorkerResponse
from app.inference.job import Job, JobStatus
from app.inference.job_builder import (
    JobPreparationService,
    build_legacy_bs_roformer_spec,
    cleanup_orphan_staging,
    normalize_bs_roformer_chunk_preset,
    recover_published_job_result,
)
from app.inference.options import extract_load_options
from app.inference.protocol import WorkerCommand, WorkerEventType
from app.models.contracts import ModelSpec
from app.storage.settings import AppSettings

logger = get_logger(__name__)

_STAGE_TO_PHASE: dict[str, JobPhase] = {
    "preparing": JobPhase.PREPARING,
    "downloading": JobPhase.PREPARING,
    "loading": JobPhase.PREPARING,
    "resampling": JobPhase.SEPARATING,
    "separating": JobPhase.SEPARATING,
    "exporting": JobPhase.EXPORTING,
}


@dataclass(slots=True)
class UIEvent:
    event_type: str
    job: Job


@final
class QueueManager:
    """Thread-safe queue coordinator backed by immutable JobRequestSnapshot and generation-scoped WorkerClient."""

    def __init__(
        self,
        settings: AppSettings,
        on_job_updated: Callable[[Job], None],
        *,
        prep_service: JobPreparationService | None = None,
        python_exe: Path | None = None,
        worker_script: Path | None = None,
        src_dir: Path | None = None,
        startup_timeout_sec: float = 15.0,
    ) -> None:
        self.settings: AppSettings = settings
        self.jobs: list[Job] = []
        self.client: WorkerClient = WorkerClient(
            self._on_worker_event,
            python_exe=python_exe,
            worker_script=worker_script,
            src_dir=src_dir,
            startup_timeout_sec=startup_timeout_sec,
        )
        self.prep_service: JobPreparationService = prep_service if prep_service is not None else JobPreparationService()
        self._owns_prep_service: bool = prep_service is None
        self.on_job_updated: Callable[[Job], None] = on_job_updated

        self.is_running: bool = False
        self.current_job: Job | None = None
        self.ui_event_queue: Queue[UIEvent] = Queue()
        self._lock: threading.RLock = threading.RLock()

        # Worker session & lifecycle guards
        self._active_gen_id: int = 0
        self._active_job_id: str | None = None
        self._active_session_key: SessionKey | None = None
        self._active_requested_device: InferenceDevice | None = None
        self._session_gen_id: int = 0

        self._cancel_requested: bool = False
        self._finalizing_job_id: str | None = None
        self._finalizing_event: threading.Event | None = None
        self._cleaned_base_dirs: set[str] = set()

        # Async snapshot preparation tracking (kept off the GUI thread)
        self._pending_prep_futures: dict[Future[Job], tuple[Future[JobRequestSnapshot], str, int]] = {}
        self._preparing_input_files: set[str] = set()
        self._prep_epoch: int = 0
        self._processing_wanted: bool = False
        self._stopped: bool = False

        # Legacy attribute kept for GUI compatibility (does not alter queued snapshots)
        self.device: str = settings.device

        if settings.output_folder:
            self._cleanup_staging_once(Path(settings.output_folder))

    @property
    def active_session_key(self) -> SessionKey | None:
        with self._lock:
            return self._active_session_key

    def _cleanup_staging_once(self, base_dir: Path) -> None:
        key = str(base_dir)
        with self._lock:
            if key in self._cleaned_base_dirs:
                return
            self._cleaned_base_dirs.add(key)
        _ = cleanup_orphan_staging(base_dir)

    def start(self) -> bool:
        return self.client.start()

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
        self.cancel_all()
        self.client.stop()
        if self._owns_prep_service:
            self.prep_service.shutdown(wait=False)

    def has_pending_preparations(self) -> bool:
        with self._lock:
            return bool(self._pending_prep_futures)

    def busy_model_ids(self) -> set[str]:
        """Model ids referenced by non-terminal jobs or loaded in the worker session (Hub must not mutate them)."""
        with self._lock:
            busy = {j.model_id for j in self.jobs if not j.is_terminal}
            if self._active_session_key is not None:
                busy.add(self._active_session_key.model_id)
            return busy

    def tracked_input_files(self) -> set[str]:
        with self._lock:
            return {j.input_file for j in self.jobs} | set(self._preparing_input_files)

    def enqueue_snapshot(self, snapshot: JobRequestSnapshot) -> Job:
        """Queues an already-prepared immutable snapshot without mutating it."""
        with self._lock:
            if self._stopped:
                raise RuntimeError("QueueManager has been stopped")
        self._cleanup_staging_once(Path(snapshot.output_policy.base_dir))
        job = Job(
            id=snapshot.job_id,
            input_file=snapshot.input_file,
            output_dir=snapshot.output_policy.target_dir,
            model_id=snapshot.model_spec_snapshot.id,
            snapshot=snapshot,
        )
        job.set_phase(JobPhase.PENDING)
        with self._lock:
            if self._stopped:
                raise RuntimeError("QueueManager has been stopped")
            self.jobs.append(job)
            self._schedule_ui_update(job)
        return job

    def _cancel_pending_preparations_locked(self) -> None:
        self._prep_epoch += 1
        items = list(self._pending_prep_futures.items())
        self._pending_prep_futures.clear()
        self._preparing_input_files.clear()
        for result_fut, (exec_fut, _input_str, _epoch) in items:
            _ = exec_fut.cancel()
            if not result_fut.done():
                _ = result_fut.cancel()

    def enqueue_async(
        self,
        *,
        input_file: str | Path,
        model_spec: ModelSpec,
        raw_options: Mapping[str, object] | None = None,
        derived_outputs_enabled: tuple[str, ...] | None = None,
        device_policy: DevicePolicy | None = None,
        artifact_policy: ArtifactPolicy | None = None,
        export_policy: ExportPolicy | None = None,
        base_output_dir: str | Path,
        export_stems: tuple[str, ...] | None = None,
    ) -> Future[Job]:
        """Prepares an immutable snapshot in a background thread and enqueues the Job on completion."""
        input_str = str(Path(input_file))
        out_str = str(Path(base_output_dir))
        frozen_opts = dict(raw_options) if raw_options is not None else None
        job_id = str(uuid.uuid4())

        result_future: Future[Job] = Future()

        with self._lock:
            if self._stopped:
                raise RuntimeError("QueueManager has been stopped")
            epoch = self._prep_epoch
            self._preparing_input_files.add(input_str)

        def _on_prepared(snapshot: JobRequestSnapshot | None, exc: Exception | None) -> None:
            should_start = False
            try:
                with self._lock:
                    stale = self._stopped or epoch != self._prep_epoch
                if stale:
                    if not result_future.done():
                        _ = result_future.cancel()
                    return

                if exc is not None or snapshot is None:
                    err_msg = str(exc) if exc is not None else "Unknown snapshot preparation failure"
                    logger.error("Failed to prepare snapshot for %s: %s", input_str, err_msg)
                    failed_job = Job(
                        id=job_id,
                        input_file=input_str,
                        output_dir=out_str,
                        model_id=model_spec.id,
                        error=err_msg,
                        error_detail=ErrorDetail(code="JOB_PREP_FAILED", message=err_msg, recoverable=False),
                    )
                    failed_job.set_phase(JobPhase.FAILED)
                    failed_job.status_text = get_translations().status.failed
                    with self._lock:
                        if self._stopped or epoch != self._prep_epoch:
                            if not result_future.done():
                                _ = result_future.cancel()
                            return
                        self.jobs.append(failed_job)
                        self._schedule_ui_update(failed_job)
                    if not result_future.done():
                        if exc is not None:
                            result_future.set_exception(exc)
                        else:
                            result_future.set_result(failed_job)
                    return

                self._cleanup_staging_once(Path(snapshot.output_policy.base_dir))
                job = Job(
                    id=snapshot.job_id,
                    input_file=snapshot.input_file,
                    output_dir=snapshot.output_policy.target_dir,
                    model_id=snapshot.model_spec_snapshot.id,
                    snapshot=snapshot,
                )
                job.set_phase(JobPhase.PENDING)
                with self._lock:
                    if self._stopped or epoch != self._prep_epoch:
                        if not result_future.done():
                            _ = result_future.cancel()
                        return
                    self.jobs.append(job)
                    self._schedule_ui_update(job)
                if not result_future.done():
                    result_future.set_result(job)
            finally:
                with self._lock:
                    _ = self._pending_prep_futures.pop(result_future, None)
                    self._preparing_input_files = {
                        item_in for _rf, (_ef, item_in, item_ep) in self._pending_prep_futures.items() if item_ep == self._prep_epoch
                    }
                    has_pending_jobs = any(j.status == JobStatus.PENDING for j in self.jobs)
                    if not self._pending_prep_futures and not has_pending_jobs and not self.is_running:
                        self._processing_wanted = False
                    should_start = (
                        self._processing_wanted
                        and not self._stopped
                        and not self.is_running
                        and self._finalizing_job_id is None
                        and has_pending_jobs
                    )
                if should_start:
                    self._process_next_job()

        with self._lock:
            if self._stopped:
                raise RuntimeError("QueueManager has been stopped")
            exec_future = self.prep_service.prepare_snapshot_async(
                input_file=input_str,
                model_spec=model_spec,
                raw_options=frozen_opts,
                derived_outputs_enabled=derived_outputs_enabled,
                export_stems=export_stems,
                device_policy=device_policy,
                artifact_policy=artifact_policy,
                export_policy=export_policy,
                base_output_dir=out_str,
                job_id=job_id,
                on_done=_on_prepared,
            )
            # Only track if _on_prepared did not already complete synchronously
            if not result_future.done() and epoch == self._prep_epoch and not self._stopped:
                self._pending_prep_futures[result_future] = (exec_future, input_str, epoch)
        return result_future

    def add_job(
        self,
        input_file: str,
        output_dir: str,
        model_id: str,
        *,
        model_spec: ModelSpec | None = None,
        raw_options: Mapping[str, object] | None = None,
    ) -> Job:
        """Synchronously prepares and enqueues an immutable Job snapshot from explicit inputs or current settings."""
        spec = model_spec if model_spec is not None else build_legacy_bs_roformer_spec(model_id)
        if raw_options is not None:
            opts: Mapping[str, object] = raw_options
        else:
            opts = {
                "chunk_preset": normalize_bs_roformer_chunk_preset(self.settings.chunk_size_preset),
                "roformer_overlap": max(1, min(16, int(self.settings.overlap))),
            }

        try:
            dev_enum = InferenceDevice(self.settings.device)
        except ValueError:
            dev_enum = InferenceDevice.AUTO

        try:
            fmt_enum = AudioExportFormat(self.settings.export_format)
        except ValueError:
            fmt_enum = AudioExportFormat.WAV_32_FLOAT

        snap = self.prep_service.prepare_snapshot(
            input_file=input_file,
            model_spec=spec,
            raw_options=opts,
            device_policy=DevicePolicy(requested_device=dev_enum, vram_limit_gb=max(0.0, float(self.settings.vram_limit))),
            artifact_policy=ArtifactPolicy(offline_mode=False),
            export_policy=ExportPolicy(
                format=fmt_enum,
                sample_rate_mode=SampleRateMode.MODEL_NATIVE,
                conflict_policy=ConflictPolicy.NEW_RUN_DIR,
                clipping_policy=ClippingPolicy.WARN_ONLY,
            ),
            base_output_dir=output_dir,
        )
        return self.enqueue_snapshot(snap)

    def start_processing(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._processing_wanted = True
            if not any(j.status == JobStatus.PENDING for j in self.jobs):
                return
        self._process_next_job()

    def remove_job(self, job_id: str) -> None:
        with self._lock:
            self.jobs = [j for j in self.jobs if j.id != job_id or j is self.current_job]

    def prioritize_job(self, job_id: str) -> None:
        with self._lock:
            job = next((j for j in self.jobs if j.id == job_id), None)
            if job and job.status == JobStatus.PENDING:
                self.jobs.remove(job)
                first_pending_idx = next(
                    (i for i, j in enumerate(self.jobs) if j.status == JobStatus.PENDING),
                    len(self.jobs),
                )
                self.jobs.insert(first_pending_idx, job)

    def cancel_current(self) -> None:
        """Cancels the active job following: stop/wait worker -> verify target_dir/manifest.json -> single terminal transition."""
        with self._lock:
            job = self.current_job
            if not self.is_running or job is None or job.is_terminal:
                return
            job_id = job.id
            gen_id = self._active_gen_id
            self._cancel_requested = True

        self._finalize_active_job(
            expected_job_id=job_id,
            expected_gen_id=gen_id,
            reason="cancel",
            error_detail=None,
            halt_queue=False,
        )

    def cancel_all(self) -> None:
        with self._lock:
            self._processing_wanted = False
            self._cancel_pending_preparations_locked()
            for job in self.jobs:
                if job.status == JobStatus.PENDING:
                    job.set_phase(JobPhase.CANCELLED)
                    job.status_text = get_translations().status.cancelled
                    job.progress_str = ""
                    self._schedule_ui_update(job)
        self.cancel_current()

    def clear_jobs(self) -> None:
        with self._lock:
            self._processing_wanted = False
            self._cancel_pending_preparations_locked()
            self.jobs = [j for j in self.jobs if j is self.current_job]

    def clear_finished_jobs(self) -> None:
        with self._lock:
            self.jobs = [j for j in self.jobs if not j.is_terminal]

    def update_pending_model(self, model_id: str) -> None:
        """No-op for Phase 2+ immutable JobRequestSnapshot guarantees; queued jobs keep their creation snapshot."""
        _ = model_id
        logger.debug("Ignoring update_pending_model because queued jobs hold immutable snapshots.")

    def update_pending_output_dir(self, output_dir: str, subfolder: bool = True) -> None:
        """No-op for Phase 2+ immutable JobRequestSnapshot guarantees; queued jobs keep their creation snapshot."""
        _ = (output_dir, subfolder)
        logger.debug("Ignoring update_pending_output_dir because queued jobs hold immutable snapshots.")

    def _is_session_reusable_locked(self, snapshot: JobRequestSnapshot, gen_id: int) -> bool:
        if self._active_session_key is None or self._session_gen_id != gen_id:
            return False
        load_opts = extract_load_options(
            snapshot.model_spec_snapshot,
            snapshot.model_options,
            precision=snapshot.device_policy.precision,
        )
        req_dev = snapshot.device_policy.requested_device
        if req_dev == InferenceDevice.AUTO:
            device_matches = self._active_requested_device == InferenceDevice.AUTO
        else:
            normalized_req_dev = "cuda:0" if req_dev == InferenceDevice.CUDA else req_dev.value
            device_matches = self._active_session_key.resolved_device == normalized_req_dev
        if not device_matches:
            return False
        candidate = SessionKey.build(
            spec=snapshot.model_spec_snapshot,
            spec_digest=snapshot.spec_digest,
            resolved_device=self._active_session_key.resolved_device,
            vram_limit_gb=snapshot.device_policy.vram_limit_gb,
            load_options=load_opts,
        )
        return candidate == self._active_session_key

    def _process_next_job(self) -> None:
        while True:
            with self._lock:
                if self.is_running or self._finalizing_job_id is not None:
                    return

                next_job = next((j for j in self.jobs if j.status == JobStatus.PENDING), None)
                if next_job is None:
                    if not self._pending_prep_futures:
                        self._processing_wanted = False
                    return

                if next_job.snapshot is None:
                    next_job.set_phase(JobPhase.FAILED)
                    next_job.error = "Missing immutable JobRequestSnapshot"
                    next_job.error_detail = ErrorDetail(
                        code="MISSING_SNAPSHOT",
                        message="Missing immutable JobRequestSnapshot",
                        recoverable=False,
                    )
                    next_job.status_text = get_translations().status.failed
                    self._schedule_ui_update(next_job)
                    continue

                snapshot = next_job.snapshot
                self.is_running = True
                self.current_job = next_job
                self._cancel_requested = False
                self._active_job_id = next_job.id
                next_job.set_phase(JobPhase.PREPARING)
                next_job.status_text = get_translations().status.starting
                self._schedule_ui_update(next_job)

                need_start = not self.client.is_alive
                gen_id = self.client.generation_id if not need_start else 0
                self._active_gen_id = gen_id

            if need_start:
                started = self.client.start()
                new_gen_id = self.client.generation_id
                with self._lock:
                    if self.current_job is not next_job or self._finalizing_job_id is not None:
                        return
                    self._active_gen_id = new_gen_id
                    gen_id = new_gen_id
                    cancelled_during_start = self._cancel_requested

                if not started:
                    # READY handshake failure: mark FAILED and stop auto-advancing queue (no infinite restart loop).
                    self._finalize_active_job(
                        expected_job_id=next_job.id,
                        expected_gen_id=gen_id,
                        reason="cancel" if cancelled_during_start else "error",
                        error_detail=None
                        if cancelled_during_start
                        else ErrorDetail(
                            code="WORKER_START_FAILED",
                            message="Worker failed READY handshake",
                            recoverable=False,
                        ),
                        halt_queue=True,
                    )
                    return

                if cancelled_during_start:
                    self._finalize_active_job(
                        expected_job_id=next_job.id,
                        expected_gen_id=gen_id,
                        reason="cancel",
                        error_detail=None,
                        halt_queue=False,
                    )
                    return

            with self._lock:
                if self.current_job is not next_job or next_job.is_terminal or self._finalizing_job_id is not None:
                    return
                if self._cancel_requested:
                    cancel_now = True
                    reusable = False
                else:
                    cancel_now = False
                    reusable = self._is_session_reusable_locked(snapshot, gen_id)

            if cancel_now:
                self._finalize_active_job(
                    expected_job_id=next_job.id,
                    expected_gen_id=gen_id,
                    reason="cancel",
                    error_detail=None,
                    halt_queue=False,
                )
                return

            if reusable:
                self._dispatch_infer(next_job.id, gen_id, snapshot)
                return

            load_opts = extract_load_options(
                snapshot.model_spec_snapshot,
                snapshot.model_options,
                precision=snapshot.device_policy.precision,
            )
            load_payload = LoadCommandPayload(
                model_spec=snapshot.model_spec_snapshot,
                device_policy=snapshot.device_policy,
                artifact_policy=snapshot.artifact_policy,
                load_options=load_opts,
            )
            logger.info("Loading model %s for job %s (gen=%d)", snapshot.model_spec_snapshot.id, next_job.id, gen_id)
            _ = self.client.send_command(
                WorkerCommand.LOAD,
                job_id=next_job.id,
                payload=load_payload,
                callback=lambda resp, jid=next_job.id, gid=gen_id: self._on_model_load_response(resp, jid, gid),
            )
            return

    def _dispatch_infer(self, job_id: str, gen_id: int, snapshot: JobRequestSnapshot) -> None:
        with self._lock:
            job = self.current_job
            if (
                job is None
                or job.id != job_id
                or self._active_gen_id != gen_id
                or job.is_terminal
                or self._finalizing_job_id is not None
            ):
                return
            if self._cancel_requested:
                pass_to_cancel = True
            else:
                pass_to_cancel = False
                job.set_phase(JobPhase.SEPARATING)
                job.status_text = get_translations().status.transforming
                self._schedule_ui_update(job)

        if pass_to_cancel:
            self._finalize_active_job(
                expected_job_id=job_id,
                expected_gen_id=gen_id,
                reason="cancel",
                error_detail=None,
                halt_queue=False,
            )
            return

        logger.info("Sending infer snapshot for job %s (gen=%d)", job_id, gen_id)
        _ = self.client.send_command(
            WorkerCommand.INFER,
            job_id=job_id,
            snapshot=snapshot,
            callback=lambda resp, jid=job_id, gid=gen_id: self._on_infer_response(resp, jid, gid),
        )

    def _on_model_load_response(self, response: WorkerResponse, expected_job_id: str, expected_gen_id: int) -> None:
        with self._lock:
            job = self.current_job
            if (
                job is None
                or job.id != expected_job_id
                or self._active_gen_id != expected_gen_id
                or response.generation_id != expected_gen_id
                or job.is_terminal
                or self._finalizing_job_id is not None
            ):
                return
            snapshot = job.snapshot
            if snapshot is None:
                return
            if self._cancel_requested:
                reason = "cancel"
                err = None
                success_load = False
            elif response.status == "success":
                if response.job_id != expected_job_id:
                    success_load = False
                    self._active_session_key = None
                    reason = "error"
                    err = ErrorDetail(
                        code="JOB_ID_MISMATCH",
                        message=f"Load response job_id ({response.job_id!r}) != expected ({expected_job_id!r})",
                        recoverable=False,
                    )
                else:
                    load_data = LoadResponseData.from_dict(response.data)
                    if (
                        load_data.model_id != snapshot.model_spec_snapshot.id
                        or load_data.revision != snapshot.model_spec_snapshot.revision
                        or load_data.backend_id != snapshot.model_spec_snapshot.backend_id
                    ):
                        success_load = False
                        self._active_session_key = None
                        reason = "error"
                        err = ErrorDetail(
                            code="LOAD_RESPONSE_MISMATCH",
                            message=(
                                "Loaded model metadata mismatch: "
                                f"got ({load_data.model_id!r}, {load_data.revision!r}, {load_data.backend_id!r})"
                            ),
                            recoverable=False,
                        )
                    else:
                        load_opts = extract_load_options(
                            snapshot.model_spec_snapshot,
                            snapshot.model_options,
                            precision=snapshot.device_policy.precision,
                        )
                        self._active_session_key = SessionKey.build(
                            spec=snapshot.model_spec_snapshot,
                            spec_digest=snapshot.spec_digest,
                            resolved_device=load_data.resolved_device,
                            vram_limit_gb=snapshot.device_policy.vram_limit_gb,
                            load_options=load_opts,
                        )
                        self._active_requested_device = snapshot.device_policy.requested_device
                        self._session_gen_id = expected_gen_id
                        job.load_telemetry = load_data.telemetry
                        success_load = True
                        reason = ""
                        err = None
            else:
                success_load = False
                self._active_session_key = None
                reason = "crash" if response.status == "worker_stopped" else "error"
                err = response.error or ErrorDetail(
                    code="MODEL_LOAD_FAILED",
                    message=response.error_message or "Unknown model load error",
                    recoverable=True,
                )

        if success_load:
            self._dispatch_infer(expected_job_id, expected_gen_id, snapshot)
        else:
            self._finalize_active_job(
                expected_job_id=expected_job_id,
                expected_gen_id=expected_gen_id,
                reason=reason,
                error_detail=err,
                halt_queue=False,
            )

    def _on_infer_response(self, response: WorkerResponse, expected_job_id: str, expected_gen_id: int) -> None:
        if response.status == "success":
            if response.job_id != expected_job_id:
                self._finalize_active_job(
                    expected_job_id=expected_job_id,
                    expected_gen_id=expected_gen_id,
                    reason="error",
                    error_detail=ErrorDetail(
                        code="JOB_ID_MISMATCH",
                        message=f"Infer response job_id ({response.job_id!r}) != expected ({expected_job_id!r})",
                        recoverable=False,
                    ),
                    halt_queue=False,
                )
                return

            try:
                job_result = JobResult.from_dict(response.data)
            except Exception as exc:
                self._finalize_active_job(
                    expected_job_id=expected_job_id,
                    expected_gen_id=expected_gen_id,
                    reason="error",
                    error_detail=ErrorDetail(code="INVALID_JOB_RESULT", message=str(exc), recoverable=False),
                    halt_queue=False,
                )
                return

            if job_result.job_id != expected_job_id:
                self._finalize_active_job(
                    expected_job_id=expected_job_id,
                    expected_gen_id=expected_gen_id,
                    reason="error",
                    error_detail=ErrorDetail(
                        code="JOB_ID_MISMATCH",
                        message=f"JobResult job_id ({job_result.job_id!r}) != expected ({expected_job_id!r})",
                        recoverable=False,
                    ),
                    halt_queue=False,
                )
                return

            with self._lock:
                job = self.current_job
                if (
                    job is None
                    or job.id != expected_job_id
                    or self._active_gen_id != expected_gen_id
                    or response.generation_id != expected_gen_id
                    or job.is_terminal
                    or self._finalizing_job_id is not None
                ):
                    return

                # Single terminal transition: FINISHED. Keep worker & SessionKey alive for next job.
                job.set_phase(JobPhase.FINISHED)
                job.result = job_result
                job.progress = 1.0
                job.progress_str = ""
                job.status_text = get_translations().status.finished
                job.error = None
                job.error_detail = None
                self._schedule_ui_update(job)
                self.current_job = None
                self._active_job_id = None
                self.is_running = False
                self._cancel_requested = False

            self._process_next_job()
            return

        err = response.error or ErrorDetail(
            code="WORKER_STOPPED" if response.status == "worker_stopped" else "INFER_FAILED",
            message=response.error_message or "Unknown inference error",
            recoverable=True,
        )
        reason = "crash" if response.status == "worker_stopped" else "error"
        self._finalize_active_job(
            expected_job_id=expected_job_id,
            expected_gen_id=expected_gen_id,
            reason=reason,
            error_detail=err,
            halt_queue=False,
        )

    def _finalize_active_job(
        self,
        *,
        expected_job_id: str,
        expected_gen_id: int,
        reason: str,
        error_detail: ErrorDetail | None,
        halt_queue: bool,
    ) -> None:
        """Stops/waits worker -> checks target_dir/manifest.json -> performs single terminal transition."""
        wait_ev: threading.Event | None = None
        snapshot: JobRequestSnapshot | None = None

        with self._lock:
            job = self.current_job
            if job is None or job.id != expected_job_id or self._active_gen_id != expected_gen_id or job.is_terminal:
                return
            if self._finalizing_job_id == expected_job_id:
                if reason == "cancel":
                    self._cancel_requested = True
                wait_ev = self._finalizing_event
                is_owner = False
            else:
                self._finalizing_job_id = expected_job_id
                self._finalizing_event = threading.Event()
                if reason == "cancel":
                    self._cancel_requested = True
                snapshot = job.snapshot
                is_owner = True

        if not is_owner:
            if wait_ev is not None:
                _ = wait_ev.wait(timeout=5.0)
            return

        recovered_result: JobResult | None = None
        try:
            # 1. Stop worker and wait for full process termination before checking filesystem commit point.
            self.client.stop(force=(reason == "cancel"))

            # 2. Check target_dir/manifest.json regardless of last observed stage event.
            if snapshot is not None:
                recovered_result = recover_published_job_result(snapshot)
                if recovered_result is None:
                    _ = cleanup_orphan_staging(Path(snapshot.output_policy.base_dir), job_id=snapshot.job_id)

            # 3. Execute single terminal transition under self._lock.
            with self._lock:
                cur = self.current_job
                if cur is not None and cur.id == expected_job_id and not cur.is_terminal:
                    t = get_translations()
                    if recovered_result is not None:
                        cur.set_phase(JobPhase.FINISHED)
                        cur.result = recovered_result
                        cur.progress = 1.0
                        cur.progress_str = ""
                        cur.status_text = t.status.finished
                        cur.error = None
                        cur.error_detail = None
                    elif self._cancel_requested or reason == "cancel":
                        cur.set_phase(JobPhase.CANCELLED)
                        cur.progress_str = ""
                        cur.status_text = t.status.cancelled
                        cur.error = None
                        cur.error_detail = None
                    else:
                        final_err = error_detail or ErrorDetail(
                            code="JOB_FAILED",
                            message="Job failed",
                            recoverable=False,
                        )
                        cur.set_phase(JobPhase.FAILED)
                        cur.error_detail = final_err
                        cur.error = f"[{final_err.code}] {final_err.message}"
                        cur.status_text = t.status.failed
                    self._schedule_ui_update(cur)

                self._active_session_key = None
                self._active_requested_device = None
                self._session_gen_id = 0
                self.current_job = None
                self._active_job_id = None
                self.is_running = False
                self._cancel_requested = False
                if halt_queue:
                    self._processing_wanted = False
        finally:
            with self._lock:
                ev = self._finalizing_event
                self._finalizing_job_id = None
                self._finalizing_event = None
                if ev is not None:
                    ev.set()

        if not halt_queue:
            self._process_next_job()

    def _on_worker_event(self, event: WorkerEvent) -> None:
        event_type = event.event
        payload = event.payload

        if event_type == "worker_stopped":
            with self._lock:
                job = self.current_job
                if (
                    job is None
                    or event.generation_id != self._active_gen_id
                    or job.is_terminal
                    or self._finalizing_job_id is not None
                ):
                    return
                job_id = job.id
                gen_id = self._active_gen_id
                is_cancel = self._cancel_requested

            exit_code = payload.get("exit_code")
            self._finalize_active_job(
                expected_job_id=job_id,
                expected_gen_id=gen_id,
                reason="cancel" if is_cancel else "crash",
                error_detail=ErrorDetail(
                    code="WORKER_CRASHED",
                    message=f"Worker process exited unexpectedly (exit_code={exit_code})",
                    recoverable=True,
                ),
                halt_queue=False,
            )
            return

        with self._lock:
            job = self.current_job
            if (
                job is None
                or event.generation_id != self._active_gen_id
                or job.is_terminal
                or self._finalizing_job_id is not None
                or self._cancel_requested
            ):
                return

            if event.job_id is not None and event.job_id != self._active_job_id:
                return
            if event_type in ("stage", "progress", "progress_text", "infer_start", "infer_done") and event.job_id != self._active_job_id:
                return

            t = get_translations()
            if event_type == WorkerEventType.MODEL_LOADING:
                job.set_phase(JobPhase.PREPARING)
                job.status_text = t.status.downloading_model
                self._schedule_ui_update(job)
            elif event_type == WorkerEventType.MODEL_LOADED:
                job.set_phase(JobPhase.PREPARING)
                job.status_text = None
                self._schedule_ui_update(job)
            elif event_type == WorkerEventType.INFER_START:
                job.set_phase(JobPhase.SEPARATING)
                job.status_text = t.status.transforming
                self._schedule_ui_update(job)
            elif event_type == "stage":
                stage = str(payload.get("stage", ""))
                detail = str(payload.get("detail", ""))
                mapped_phase = _STAGE_TO_PHASE.get(stage)
                if mapped_phase is not None:
                    job.set_phase(mapped_phase)
                if detail:
                    job.status_text = detail
                self._schedule_ui_update(job)
            elif event_type == WorkerEventType.PROGRESS:
                prog_val = float(cast(int | float, payload.get("progress", 0.0)))
                text_val = str(payload.get("text", ""))
                stage_val = str(payload.get("stage", ""))

                mapped_phase = _STAGE_TO_PHASE.get(stage_val)
                if mapped_phase is not None:
                    job.set_phase(mapped_phase)

                job.progress = max(0.0, min(1.0, prog_val))
                if stage_val == "downloading":
                    job.status_text = t.status.downloading
                    job.progress_str = text_val
                elif stage_val in ("separating", "resampling", "exporting"):
                    job.status_text = t.status.transforming
                    job.progress_str = text_val
                else:
                    job.status_text = text_val or t.status.processing
                    job.progress_str = text_val or f"{int(job.progress * 100)}%"
                self._schedule_ui_update(job)
            elif event_type == WorkerEventType.PROGRESS_TEXT:
                text = str(payload.get("text", ""))
                job.status_text = t.status.starting if "Loading audio" in text else text
                logger.info("Job status update: %s", text)
                self._schedule_ui_update(job)
            elif event_type == WorkerEventType.INFER_DONE:
                pass

    def _schedule_ui_update(self, job: Job) -> None:
        self.ui_event_queue.put(UIEvent(event_type="update", job=job))

    def process_ui_events(self) -> None:
        """Drains pending job status events from worker callbacks on the UI event loop."""
        while True:
            try:
                event = self.ui_event_queue.get_nowait()
                if event.event_type == "update":
                    self.on_job_updated(event.job)
            except Empty:
                break
