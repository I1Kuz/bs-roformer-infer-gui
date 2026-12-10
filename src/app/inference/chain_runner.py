"""Multi-step AI Audio Lab chain execution engine with Stage-by-Stage batching and staging cleanup."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import final

from app.audio_engine.contracts import MixerSessionRequest, TrackSource
from app.audio_lab.contracts import DspStepSpec
from app.audio_lab.runner import DspSubprocessResult, run_dsp_subprocess
from app.core.logging import get_logger
from app.inference.chains import (
    ChainSpec,
    ChainStep,
    DspStep,
    SeparateStep,
    validate_chain_spec,
)
from app.inference.contracts import (
    ArtifactPolicy,
    AudioExportFormat,
    ClippingPolicy,
    ConflictPolicy,
    DevicePolicy,
    ExportPolicy,
    InferenceDevice,
    SampleRateMode,
)
from app.inference.job import Job, JobStatus
from app.inference.job_builder import build_raw_options_for_spec
from app.inference.queue_manager import QueueManager
from app.models.manager import ModelManager
from app.storage.settings import AppSettings

logger = get_logger(__name__)

_EXTENSION_BY_FORMAT: dict[AudioExportFormat, str] = {
    AudioExportFormat.WAV_16: ".wav",
    AudioExportFormat.WAV_24: ".wav",
    AudioExportFormat.WAV_32_FLOAT: ".wav",
    AudioExportFormat.FLAC: ".flac",
    AudioExportFormat.MP3_320: ".mp3",
}


class ChainExecutionError(RuntimeError):
    """Structured error raised on chain preflight, execution, cancellation, or timeout."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code: str = code


@dataclass(frozen=True, slots=True)
class ChainProgressEvent:
    step_index: int
    total_steps: int
    step_id: str
    track_index: int
    total_tracks: int
    message: str


@dataclass(frozen=True, slots=True)
class ChainStepRecord:
    step_index: int
    step_id: str
    kind: str  # "separate" | "dsp"
    model_or_op: str
    input_file: str
    output_file: str
    stem_selector: str | None = None
    digest: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "step_index": self.step_index,
            "step_id": self.step_id,
            "kind": self.kind,
            "model_or_op": self.model_or_op,
            "input_file": self.input_file,
            "output_file": self.output_file,
            "stem_selector": self.stem_selector,
            "digest": self.digest,
        }


@dataclass(frozen=True, slots=True)
class ChainTrackResult:
    input_file: Path
    final_output: Path
    manifest_path: Path
    step_records: tuple[ChainStepRecord, ...] = field(default_factory=tuple)
    intermediate_files: tuple[tuple[str, Path], ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ChainExecutionResult:
    run_id: str
    chain: ChainSpec
    track_results: tuple[ChainTrackResult, ...]
    staging_dir: Path


DspRunnerCallback = Callable[
    [Path, Sequence[DspStepSpec], Path, AudioExportFormat, threading.Event | None],
    DspSubprocessResult,
]


def _default_dsp_runner(
    input_path: Path,
    steps: Sequence[DspStepSpec],
    output_path: Path,
    export_format: AudioExportFormat,
    cancel_event: threading.Event | None,
) -> DspSubprocessResult:
    return run_dsp_subprocess(
        input_path,
        steps,
        output_path,
        export_format=export_format,
        cancel_event=cancel_event,
    )


def build_session_from_chain_result(track_result: ChainTrackResult, *, chain_name: str) -> MixerSessionRequest:
    """Builds an A/B preview session (Original <-> Final Output, plus muted Step 1..N when kept)."""
    tracks: list[TrackSource] = [
        TrackSource(
            track_id="original",
            label=f"Original ({track_result.input_file.name})",
            kind="original",
            path=str(track_result.input_file),
            gain=1.0,
            mute=False,
        ),
        TrackSource(
            track_id="final",
            label=f"Final ({track_result.final_output.name})",
            kind="stem",
            path=str(track_result.final_output),
            gain=1.0,
            mute=False,
        ),
    ]
    for idx, (label, step_path) in enumerate(track_result.intermediate_files):
        if step_path.is_file():
            tracks.append(
                TrackSource(
                    track_id=f"step_{idx}_{label}",
                    label=f"Step {idx + 1}: {label}",
                    kind="stem",
                    path=str(step_path),
                    gain=1.0,
                    mute=True,
                )
            )
    return MixerSessionRequest(
        title=track_result.input_file.stem,
        model_name=chain_name,
        tracks=tuple(tracks),
        attenuation_factor=1.0,
    )


def _unique_target_path(directory: Path, stem: str, ext: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}{ext}"
    if not candidate.exists():
        return candidate
    idx = 1
    while True:
        cand = directory / f"{stem}_{idx}{ext}"
        if not cand.exists():
            return cand
        idx += 1


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.tmp{dst.suffix}")
    try:
        _ = shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _extract_selected_stem_path(job: Job, stem_selector: str) -> Path:
    if job.result is None:
        raise ChainExecutionError("MISSING_JOB_RESULT", f"Step job {job.id} finished without JobResult")
    for info in (*job.result.created_files, *job.result.existing_files):
        if info.stem == stem_selector:
            p = Path(info.path)
            if p.is_file():
                return p
    raise ChainExecutionError(
        "MISSING_STEP_OUTPUT",
        f"Job {job.id} did not produce expected stem '{stem_selector}'",
    )


@final
class ChainRunner:
    """Executes multi-step Separate + DSP chains over one or more audio files via QueueManager."""

    def __init__(
        self,
        *,
        queue_manager: QueueManager,
        model_manager: ModelManager,
        settings: AppSettings,
        dsp_runner: DspRunnerCallback | None = None,
    ) -> None:
        self._queue: QueueManager = queue_manager
        self._models: ModelManager = model_manager
        self._settings: AppSettings = settings
        self._dsp_runner: DspRunnerCallback = dsp_runner if dsp_runner is not None else _default_dsp_runner

    def _check_cancelled(self, cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            self._queue.cancel_all()
            raise ChainExecutionError("CANCELLED", "Chain execution cancelled by user")

    def _device_policy_for(self, step: SeparateStep) -> DevicePolicy:
        if step.device_policy is not None:
            return step.device_policy
        try:
            dev = InferenceDevice(self._settings.device)
        except ValueError:
            dev = InferenceDevice.AUTO
        return DevicePolicy(
            requested_device=dev,
            vram_limit_gb=max(0.0, float(self._settings.vram_limit)),
        )

    def _run_separate_stage(
        self,
        *,
        step: SeparateStep,
        step_idx: int,
        is_final: bool,
        chain: ChainSpec,
        track_inputs: Sequence[tuple[int, Path]],
        step_staging_dir: Path,
        offline_mode: bool,
        cancel_event: threading.Event | None,
        on_progress: Callable[[ChainProgressEvent], None] | None,
        total_tracks: int,
    ) -> dict[int, tuple[Path, str | None]]:
        spec = self._models.get_model_spec(step.model_id)
        if spec is None:
            raise ChainExecutionError("UNKNOWN_MODEL", f"Unknown model '{step.model_id}' for step '{step.step_id}'")

        # Intermediates MUST remain lossless float32 WAV with model-native SR and zero attenuation.
        if is_final:
            export_policy = ExportPolicy(
                format=chain.export_format,
                sample_rate_mode=chain.sample_rate_mode,
                conflict_policy=ConflictPolicy.NEW_RUN_DIR,
                clipping_policy=chain.clipping_policy,
            )
        else:
            export_policy = ExportPolicy(
                format=AudioExportFormat.WAV_32_FLOAT,
                sample_rate_mode=SampleRateMode.MODEL_NATIVE,
                conflict_policy=ConflictPolicy.NEW_RUN_DIR,
                clipping_policy=ClippingPolicy.WARN_ONLY,
            )

        derived_enabled: tuple[str, ...]
        export_stems: tuple[str, ...]
        if step.stem_selector in spec.stems:
            derived_enabled = ()
            export_stems = (step.stem_selector,)
        else:
            derived_enabled = (step.stem_selector,)
            export_stems = ()

        merged_opts = build_raw_options_for_spec(
            spec,
            chunk_size_preset=self._settings.chunk_size_preset,
            overlap=self._settings.overlap,
            tta=False,
            batch_size=max(1, int(self._settings.batch_size)),
            overrides=step.raw_options,
        )
        # Explicit raw_options from the chain step always override global defaults.
        merged_opts.update(dict(step.raw_options))

        submitted: list[tuple[int, Job]] = []
        dev_policy = self._device_policy_for(step)
        artifact_policy = ArtifactPolicy(offline_mode=offline_mode)

        for track_idx, in_path in track_inputs:
            self._check_cancelled(cancel_event)
            track_dir = step_staging_dir / f"track_{track_idx}"
            track_dir.mkdir(parents=True, exist_ok=True)
            snap = self._queue.prep_service.prepare_snapshot(
                input_file=in_path,
                model_spec=spec,
                raw_options=merged_opts,
                derived_outputs_enabled=derived_enabled,
                export_stems=export_stems,
                device_policy=dev_policy,
                artifact_policy=artifact_policy,
                export_policy=export_policy,
                base_output_dir=track_dir,
            )
            job = self._queue.enqueue_snapshot(snap)
            submitted.append((track_idx, job))

        if on_progress is not None and submitted:
            on_progress(
                ChainProgressEvent(
                    step_index=step_idx,
                    total_steps=len(chain.steps),
                    step_id=step.step_id,
                    track_index=submitted[0][0],
                    total_tracks=total_tracks,
                    message=f"Running {spec.name} ({len(submitted)} file(s))...",
                )
            )

        self._queue.start_processing()

        outputs: dict[int, tuple[Path, str | None]] = {}
        remaining = list(submitted)
        while remaining:
            self._check_cancelled(cancel_event)
            next_remaining: list[tuple[int, Job]] = []
            for track_idx, job in remaining:
                if not job.is_terminal:
                    next_remaining.append((track_idx, job))
                    continue
                if job.status != JobStatus.FINISHED:
                    self._queue.cancel_all()
                    err_msg = job.error or f"Step '{step.step_id}' failed for track #{track_idx + 1}"
                    raise ChainExecutionError("STEP_FAILED", err_msg)
                out_path = _extract_selected_stem_path(job, step.stem_selector)
                manifest_ref = job.result.manifest_path if job.result is not None else None
                outputs[track_idx] = (out_path, manifest_ref)
                if on_progress is not None:
                    on_progress(
                        ChainProgressEvent(
                            step_index=step_idx,
                            total_steps=len(chain.steps),
                            step_id=step.step_id,
                            track_index=track_idx,
                            total_tracks=total_tracks,
                            message=f"Completed {step.step_id} ({len(outputs)}/{len(submitted)})",
                        )
                    )
            remaining = next_remaining
            if remaining:
                time.sleep(0.025)
        return outputs

    def _run_dsp_stage(
        self,
        *,
        step: DspStep,
        step_idx: int,
        is_final: bool,
        chain: ChainSpec,
        track_inputs: Sequence[tuple[int, Path]],
        step_staging_dir: Path,
        cancel_event: threading.Event | None,
        on_progress: Callable[[ChainProgressEvent], None] | None,
        total_tracks: int,
    ) -> dict[int, tuple[Path, str | None]]:
        fmt = chain.export_format if is_final else AudioExportFormat.WAV_32_FLOAT
        ext = _EXTENSION_BY_FORMAT.get(fmt, ".wav")
        outputs: dict[int, tuple[Path, str | None]] = {}
        for track_idx, in_path in track_inputs:
            self._check_cancelled(cancel_event)
            if on_progress is not None:
                on_progress(
                    ChainProgressEvent(
                        step_index=step_idx,
                        total_steps=len(chain.steps),
                        step_id=step.step_id,
                        track_index=track_idx,
                        total_tracks=total_tracks,
                        message=f"Running DSP {step.dsp.operation} on {in_path.name}...",
                    )
                )
            out_path = step_staging_dir / f"track_{track_idx}" / f"{step.step_id}{ext}"
            res = self._dsp_runner(in_path, (step.dsp,), out_path, fmt, cancel_event)
            outputs[track_idx] = (res.output_path, step.dsp.dsp_digest())
        return outputs

    def _execute_stage(
        self,
        *,
        step: ChainStep,
        step_idx: int,
        is_final: bool,
        chain: ChainSpec,
        track_inputs: Sequence[tuple[int, Path]],
        step_staging_dir: Path,
        offline_mode: bool,
        cancel_event: threading.Event | None,
        on_progress: Callable[[ChainProgressEvent], None] | None,
        total_tracks: int,
    ) -> dict[int, tuple[Path, str | None]]:
        if isinstance(step, SeparateStep):
            return self._run_separate_stage(
                step=step,
                step_idx=step_idx,
                is_final=is_final,
                chain=chain,
                track_inputs=track_inputs,
                step_staging_dir=step_staging_dir,
                offline_mode=offline_mode,
                cancel_event=cancel_event,
                on_progress=on_progress,
                total_tracks=total_tracks,
            )
        return self._run_dsp_stage(
            step=step,
            step_idx=step_idx,
            is_final=is_final,
            chain=chain,
            track_inputs=track_inputs,
            step_staging_dir=step_staging_dir,
            cancel_event=cancel_event,
            on_progress=on_progress,
            total_tracks=total_tracks,
        )

    def _record_stage_outputs(
        self,
        *,
        step: ChainStep,
        step_idx: int,
        is_final: bool,
        chain: ChainSpec,
        run_id: str,
        out_root: Path,
        resolved_inputs: Sequence[Path],
        stage_out: dict[int, tuple[Path, str | None]],
        current_by_track: dict[int, Path],
        records_by_track: dict[int, list[ChainStepRecord]],
        intermediates_by_track: dict[int, list[tuple[str, Path]]],
    ) -> None:
        for track_idx, (out_file, digest_or_manifest) in stage_out.items():
            prev_in = current_by_track[track_idx]
            kept_path = out_file
            if not is_final and chain.keep_intermediate:
                inter_dir = out_root / f"{resolved_inputs[track_idx].stem}__chain_{chain.id}_{run_id[:6]}"
                kept_path = inter_dir / f"step_{step_idx + 1}_{step.step_id}{out_file.suffix}"
                _atomic_copy_file(out_file, kept_path)
                intermediates_by_track[track_idx].append((step.step_id, kept_path))
            records_by_track[track_idx].append(
                ChainStepRecord(
                    step_index=step_idx,
                    step_id=step.step_id,
                    kind="separate" if isinstance(step, SeparateStep) else "dsp",
                    model_or_op=step.model_id if isinstance(step, SeparateStep) else step.dsp.operation,
                    input_file=str(prev_in),
                    output_file=str(kept_path),
                    stem_selector=step.stem_selector if isinstance(step, SeparateStep) else None,
                    digest=digest_or_manifest,
                )
            )
            current_by_track[track_idx] = out_file

    def run_chain(
        self,
        chain: ChainSpec,
        input_files: Sequence[Path],
        output_dir: Path,
        *,
        offline_mode: bool | None = None,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[ChainProgressEvent], None] | None = None,
    ) -> ChainExecutionResult:
        """Validates ``chain`` and executes all steps across ``input_files``, returning final outputs."""
        if not input_files:
            raise ChainExecutionError("EMPTY_INPUTS", "No audio files supplied to ChainRunner")

        resolved_inputs = [Path(p).resolve() for p in input_files]
        for p in resolved_inputs:
            if not p.is_file():
                raise ChainExecutionError("INPUT_FILE_MISSING", f"Input audio file not found: {p}")

        offline = bool(self._settings.offline_mode) if offline_mode is None else bool(offline_mode)
        validation = validate_chain_spec(chain, self._models, offline_mode=offline)
        if not validation.valid:
            raise ChainExecutionError("CHAIN_INVALID", "; ".join(validation.errors))

        run_id = uuid.uuid4().hex[:12]
        out_root = output_dir.resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        staging_run_dir = out_root / ".chain_staging" / run_id
        staging_run_dir.mkdir(parents=True, exist_ok=True)

        total_tracks = len(resolved_inputs)
        total_steps = len(chain.steps)
        records_by_track: dict[int, list[ChainStepRecord]] = {i: [] for i in range(total_tracks)}
        intermediates_by_track: dict[int, list[tuple[str, Path]]] = {i: [] for i in range(total_tracks)}
        current_by_track: dict[int, Path] = dict(enumerate(resolved_inputs))

        try:
            if chain.batch_by_stage and total_tracks > 1:
                for step_idx, step in enumerate(chain.steps):
                    self._check_cancelled(cancel_event)
                    is_final = step_idx == total_steps - 1
                    step_dir = staging_run_dir / f"step_{step_idx}_{step.step_id}"
                    inputs_pair = [(idx, current_by_track[idx]) for idx in range(total_tracks)]
                    stage_out = self._execute_stage(
                        step=step,
                        step_idx=step_idx,
                        is_final=is_final,
                        chain=chain,
                        track_inputs=inputs_pair,
                        step_staging_dir=step_dir,
                        offline_mode=offline,
                        cancel_event=cancel_event,
                        on_progress=on_progress,
                        total_tracks=total_tracks,
                    )
                    self._record_stage_outputs(
                        step=step,
                        step_idx=step_idx,
                        is_final=is_final,
                        chain=chain,
                        run_id=run_id,
                        out_root=out_root,
                        resolved_inputs=resolved_inputs,
                        stage_out=stage_out,
                        current_by_track=current_by_track,
                        records_by_track=records_by_track,
                        intermediates_by_track=intermediates_by_track,
                    )
            else:
                for track_idx, _orig_path in enumerate(resolved_inputs):
                    for step_idx, step in enumerate(chain.steps):
                        self._check_cancelled(cancel_event)
                        is_final = step_idx == total_steps - 1
                        step_dir = staging_run_dir / f"step_{step_idx}_{step.step_id}"
                        stage_out = self._execute_stage(
                            step=step,
                            step_idx=step_idx,
                            is_final=is_final,
                            chain=chain,
                            track_inputs=[(track_idx, current_by_track[track_idx])],
                            step_staging_dir=step_dir,
                            offline_mode=offline,
                            cancel_event=cancel_event,
                            on_progress=on_progress,
                            total_tracks=total_tracks,
                        )
                        self._record_stage_outputs(
                            step=step,
                            step_idx=step_idx,
                            is_final=is_final,
                            chain=chain,
                            run_id=run_id,
                            out_root=out_root,
                            resolved_inputs=resolved_inputs,
                            stage_out=stage_out,
                            current_by_track=current_by_track,
                            records_by_track=records_by_track,
                            intermediates_by_track=intermediates_by_track,
                        )

            track_results: list[ChainTrackResult] = []
            for track_idx, orig_path in enumerate(resolved_inputs):
                final_staged = current_by_track[track_idx]
                final_ext = _EXTENSION_BY_FORMAT.get(chain.export_format, final_staged.suffix or ".wav")
                published_final = _unique_target_path(out_root, f"{orig_path.stem}__{chain.id}", final_ext)
                _atomic_copy_file(final_staged, published_final)

                manifest_path = published_final.with_name(f"{published_final.stem}.chain_manifest.json")
                manifest_payload: dict[str, object] = {
                    "schema_version": chain.schema_version,
                    "run_id": run_id,
                    "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    "chain": chain.to_dict(),
                    "input_file": str(orig_path),
                    "final_output": str(published_final),
                    "intermediates": [
                        {"label": label, "path": str(path)} for label, path in intermediates_by_track[track_idx]
                    ],
                    "steps": [rec.to_dict() for rec in records_by_track[track_idx]],
                }
                tmp_manifest = manifest_path.with_name(f".{manifest_path.stem}.tmp.json")
                try:
                    _ = tmp_manifest.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
                    os.replace(tmp_manifest, manifest_path)
                finally:
                    tmp_manifest.unlink(missing_ok=True)

                track_results.append(
                    ChainTrackResult(
                        input_file=orig_path,
                        final_output=published_final,
                        manifest_path=manifest_path,
                        step_records=tuple(records_by_track[track_idx]),
                        intermediate_files=tuple(intermediates_by_track[track_idx]),
                    )
                )
            return ChainExecutionResult(
                run_id=run_id,
                chain=chain,
                track_results=tuple(track_results),
                staging_dir=staging_run_dir,
            )
        finally:
            shutil.rmtree(staging_run_dir, ignore_errors=True)
            staging_root = out_root / ".chain_staging"
            if staging_root.is_dir() and not any(staging_root.iterdir()):
                staging_root.rmdir()
