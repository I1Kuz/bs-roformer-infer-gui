# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownParameterType=false
# pyright: reportMissingImports=false, reportOptionalMemberAccess=false
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess as sp
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast, final

from app.core.logging import get_logger
from app.inference.adapters.base import BackendAdapter, ProgressCallback, RawSeparationOutput
from app.inference.contracts import (
    AudioExportFormat,
    ClippingPolicy,
    ConflictPolicy,
    ExportedFileInfo,
    InputFingerprint,
    JobRequestSnapshot,
    JobResult,
    PublishManifest,
    SampleRateMode,
    compute_result_compat_digest,
)
from app.inference.file_lock import ExclusiveFileLock
from app.inference.options import TypedOptions
from app.models.contracts import SCHEMA_VERSION

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

logger = get_logger(__name__)


class PipelineError(RuntimeError):
    """Structured error raised by AudioPipeline."""

    def __init__(self, code: str, message: str, *, recoverable: bool = True) -> None:
        super().__init__(message)
        self.code: str = code
        self.message: str = message
        self.recoverable: bool = recoverable


def get_resampler_identity() -> str:
    """Returns exact resampler library, version, and quality preset identifier for compatibility digests."""
    if importlib.util.find_spec("soxr") is None:
        raise PipelineError(
            "RESAMPLER_UNAVAILABLE",
            "Mandatory resampler package 'soxr' is not installed",
            recoverable=False,
        )
    import soxr

    ver = getattr(soxr, "__version__", "unknown")
    return f"soxr=={ver}:HQ"


def resample_audio(
    audio: NDArray[np.float32],
    src_sr: int,
    dst_sr: int,
) -> NDArray[np.float32]:
    """Deterministic CPU float32 resampler strictly using soxr(quality='HQ')."""
    import numpy as np

    if src_sr == dst_sr:
        return np.ascontiguousarray(audio, dtype=np.float32)

    if importlib.util.find_spec("soxr") is None:
        raise PipelineError(
            "RESAMPLER_UNAVAILABLE",
            "Mandatory resampler package 'soxr' is not installed",
            recoverable=False,
        )
    import soxr

    resampled = soxr.resample(audio, src_sr, dst_sr, quality="HQ")
    return np.ascontiguousarray(np.asarray(resampled, dtype=np.float32), dtype=np.float32)


def _tail_align_1d_or_2d(
    arr: NDArray[np.float32],
    target_len: int,
) -> NDArray[np.float32]:
    import numpy as np

    cur_len = int(arr.shape[0])
    if cur_len == target_len:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if cur_len > target_len:
        return np.ascontiguousarray(arr[:target_len], dtype=np.float32)
    pad_len = target_len - cur_len
    pad_width = ((0, pad_len), (0, 0)) if arr.ndim == 2 else (0, pad_len)
    return np.ascontiguousarray(np.pad(arr, pad_width, mode="constant"), dtype=np.float32)


def _read_and_verify_input(snapshot: JobRequestSnapshot) -> bytes:
    """Reads input_file ONCE into memory and verifies byte count + SHA-256 against snapshot."""
    input_path = Path(snapshot.input_file)
    try:
        raw_bytes = input_path.read_bytes()
    except FileNotFoundError as exc:
        raise PipelineError("INPUT_FILE_MISSING", f"Input file not found: {input_path}", recoverable=False) from exc
    except OSError as exc:
        raise PipelineError("INPUT_READ_ERROR", f"Failed to read input file {input_path}: {exc}", recoverable=False) from exc

    actual_fp = InputFingerprint(
        size_bytes=len(raw_bytes),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )
    if actual_fp != snapshot.input_fingerprint:
        raise PipelineError(
            "INPUT_FILE_MODIFIED",
            f"Input file {input_path} changed since snapshot creation",
            recoverable=False,
        )
    return raw_bytes


def _decode_audio_bytes(raw_bytes: bytes) -> tuple[NDArray[np.float32], int]:
    """Decodes raw audio bytes into CPU float32 array shaped (N, C) and returns (audio, sample_rate)."""
    import numpy as np
    import soundfile as sf

    try:
        mix, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception as read_err:
        try:
            proc = sp.run(
                ["ffmpeg", "-y", "-i", "pipe:0", "-f", "wav", "pipe:1"],
                input=raw_bytes,
                check=True,
                stdout=sp.PIPE,
                stderr=sp.DEVNULL,
            )
            mix, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=True)
        except Exception:
            raise PipelineError("UNSUPPORTED_INPUT", f"Failed to decode audio: {read_err}", recoverable=False) from read_err

    arr = np.ascontiguousarray(np.asarray(mix, dtype=np.float32), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] not in (1, 2):
        ch = arr.shape[1] if arr.ndim == 2 else 0
        raise PipelineError("UNSUPPORTED_CHANNELS", f"Unsupported channel count {ch}; only mono/stereo supported", recoverable=False)
    if arr.shape[0] <= 0 or not np.all(np.isfinite(arr)):
        raise PipelineError("UNSUPPORTED_INPUT", "Audio input is empty or contains NaN/Inf", recoverable=False)
    return arr, int(sr)


def _find_compatible_published_result(
    snapshot: JobRequestSnapshot,
    compat_digest: str,
) -> JobResult | None:
    """Scans base_dir under .publish.lock for a complete compatible PublishManifest."""
    base_dir = Path(snapshot.output_policy.base_dir)
    if not base_dir.is_dir():
        return None

    for entry in sorted(base_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        manifest_path = entry / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = PublishManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
        except Exception:
            continue
        if manifest.result_compat_digest != compat_digest or manifest.spec_digest != snapshot.spec_digest:
            continue

        resolved_entry = entry.resolve()
        files_ok = True
        for file_info in manifest.created_files:
            fp = Path(file_info.path)
            try:
                resolved_fp = fp.resolve()
                if not resolved_fp.is_relative_to(resolved_entry):
                    files_ok = False
                    break
                if not resolved_fp.is_file():
                    files_ok = False
                    break
                sz = resolved_fp.stat().st_size
                if sz <= 0 or sz != file_info.size_bytes:
                    files_ok = False
                    break
            except OSError:
                files_ok = False
                break

        if not files_ok:
            continue

        return JobResult(
            job_id=snapshot.job_id,
            status="Finished",
            output_dir=str(entry),
            manifest_path=str(manifest_path),
            resolved_device=manifest.resolved_device,
            resolved_options=manifest.resolved_options,
            source_sample_rate=manifest.source_sample_rate,
            processing_sample_rate=manifest.processing_sample_rate,
            export_sample_rate=manifest.export_sample_rate,
            attenuation_factor=manifest.attenuation_factor,
            skipped_existing=True,
            reused_from_job_id=manifest.job_id,
            created_files=(),
            existing_files=manifest.created_files,
            warnings=manifest.warnings,
        )
    return None


@final
class AudioPipeline:
    """Owns decoding, resampling, channel routing, derived_outputs, clipping control, and atomic publication."""

    def run(
        self,
        *,
        snapshot: JobRequestSnapshot,
        adapter: BackendAdapter,
        typed_options: TypedOptions,
        resolved_options: dict[str, int | float | bool | str | None],
        resolved_device: str,
        precision: str,
        seed: int | None,
        backend_runtime_version: str,
        progress_cb: ProgressCallback,
        on_stage: Callable[[str, str], None] | None = None,
        before_commit_hook: Callable[[Path], None] | None = None,
    ) -> JobResult:
        import numpy as np
        import soundfile as sf

        spec = snapshot.model_spec_snapshot
        contract = spec.audio_contract
        native_sr = contract.native_sample_rate
        canonical_ch = contract.canonical_channels

        def _stage(stage: str, detail: str) -> None:
            if on_stage is not None:
                on_stage(stage, detail)

        # 1. Open input ONCE & verify fingerprint
        _stage("preparing", f"Verifying {Path(snapshot.input_file).name}")
        raw_bytes = _read_and_verify_input(snapshot)

        # 2. Decode and inspect channels/finiteness
        mix_orig, source_sr = _decode_audio_bytes(raw_bytes)
        n_orig = int(mix_orig.shape[0])
        orig_ch = int(mix_orig.shape[1])
        original_mono = orig_ch == 1

        if original_mono and "mono" not in contract.supported_channels:
            raise PipelineError("UNSUPPORTED_CHANNELS", "Model does not support mono input", recoverable=False)
        if not original_mono and "stereo" not in contract.supported_channels:
            raise PipelineError("UNSUPPORTED_CHANNELS", "Model does not support stereo input", recoverable=False)

        # 3. Convert channels to model canonical_channels
        if orig_ch == canonical_ch:
            mix_canon = mix_orig
        elif orig_ch == 1 and canonical_ch == 2:
            mix_canon = np.ascontiguousarray(np.repeat(mix_orig, 2, axis=1), dtype=np.float32)
        elif orig_ch == 2 and canonical_ch == 1:
            if contract.stereo_to_mono_policy == "reject":
                raise PipelineError("UNSUPPORTED_CHANNELS", "Model stereo_to_mono_policy='reject'", recoverable=False)
            mix_canon = np.ascontiguousarray(
                ((mix_orig[:, 0] + mix_orig[:, 1]) * np.float32(0.5))[:, None],
                dtype=np.float32,
            )
        else:
            raise PipelineError("UNSUPPORTED_CHANNELS", f"Cannot map {orig_ch} channels to {canonical_ch}", recoverable=False)

        # 4. Resample mixture to native_sample_rate if needed
        export_sr = source_sr if snapshot.export_policy.sample_rate_mode == SampleRateMode.SOURCE else native_sr
        resampler_id = get_resampler_identity() if (source_sr != native_sr or export_sr != native_sr) else "none"
        effective_resolved_options: dict[str, int | float | bool | str | None] = dict(resolved_options)
        effective_resolved_options["resampler"] = resampler_id

        if source_sr != native_sr:
            _stage("resampling", f"Resampling {source_sr} Hz -> {native_sr} Hz")
            model_mix = resample_audio(mix_canon, source_sr, native_sr)
        else:
            model_mix = np.ascontiguousarray(mix_canon, dtype=np.float32)

        if model_mix.shape[0] <= 0 or not np.all(np.isfinite(model_mix)):
            raise PipelineError("UNSUPPORTED_INPUT", "Audio became empty or non-finite after resampling", recoverable=False)
        n_in = int(model_mix.shape[0])

        # 5. Compute result_compat_digest AFTER resolving runtime params & resampler identity, BEFORE SKIP_IF_COMPATIBLE scan
        compat_digest = compute_result_compat_digest(
            input_fingerprint=snapshot.input_fingerprint,
            model_id=spec.id,
            revision=spec.revision,
            spec_digest=snapshot.spec_digest,
            resolved_options=effective_resolved_options,
            resolved_device=resolved_device,
            precision=precision,
            seed=seed,
            derived_outputs_enabled=snapshot.derived_outputs_enabled,
            export_policy=snapshot.export_policy,
            backend_runtime_version=backend_runtime_version,
            export_stems=snapshot.export_stems,
        )

        base_dir = Path(snapshot.output_policy.base_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        publish_lock_path = base_dir / ".publish.lock"

        if snapshot.export_policy.conflict_policy == ConflictPolicy.SKIP_IF_COMPATIBLE:
            with ExclusiveFileLock(publish_lock_path, timeout_sec=15.0):
                reused = _find_compatible_published_result(snapshot, compat_digest)
            if reused is not None:
                return reused

        # 6. Run neural separation through BackendAdapter
        _stage("separating", f"Running {spec.name}")
        raw_out: RawSeparationOutput = adapter.separate(
            model_mix,
            native_sr,
            typed_options,
            progress_cb,
        )

        # 7. Validate adapter output keys, shapes, sample rate, finiteness, and tail length
        if set(raw_out.stems.keys()) != set(spec.stems):
            raise PipelineError(
                "STEM_SET_MISMATCH",
                f"Expected stems {sorted(spec.stems)}, got {sorted(raw_out.stems.keys())}",
                recoverable=False,
            )
        if raw_out.actual_sample_rate != native_sr:
            raise PipelineError(
                "INVALID_MODEL_OUTPUT",
                f"Adapter returned actual_sample_rate={raw_out.actual_sample_rate}, expected {native_sr}",
                recoverable=False,
            )

        warnings: list[str] = []
        aligned_stems: dict[str, NDArray[np.float32]] = {}
        for stem_name in spec.stems:
            arr_obj = cast(object, raw_out.stems[stem_name])
            if not isinstance(arr_obj, np.ndarray) or arr_obj.ndim != 2 or arr_obj.shape[1] != canonical_ch:
                raise PipelineError(
                    "INVALID_MODEL_OUTPUT",
                    f"Stem {stem_name!r} has invalid shape/type (expected (N, {canonical_ch}) ndarray)",
                    recoverable=False,
                )
            arr = arr_obj
            if arr.dtype != np.float32:
                raise PipelineError(
                    "INVALID_MODEL_OUTPUT",
                    f"Stem {stem_name!r} has dtype {arr.dtype}, expected float32",
                    recoverable=False,
                )
            if not np.all(np.isfinite(arr)):
                raise PipelineError(
                    "INVALID_MODEL_OUTPUT",
                    f"Stem {stem_name!r} contains NaN or Inf values",
                    recoverable=False,
                )
            contig = np.ascontiguousarray(arr, dtype=np.float32)
            n_out = int(contig.shape[0])
            diff = abs(n_out - n_in)
            if diff > contract.length_tolerance_samples:
                raise PipelineError(
                    "OUTPUT_LENGTH_MISMATCH",
                    f"Stem {stem_name!r} length {n_out} differs from input {n_in} by {diff} > tolerance {contract.length_tolerance_samples}",
                    recoverable=False,
                )
            if n_out != n_in:
                msg = f"Aligned tail of stem '{stem_name}' from {n_out} to {n_in} samples"
                logger.warning(msg)
                warnings.append(msg)
            aligned_stems[stem_name] = _tail_align_1d_or_2d(contig, n_in)

        # 8. Compute derived_outputs in float32 at native_sample_rate BEFORE final resample / downmix / attenuation / export
        outputs: dict[str, NDArray[np.float32]] = {}
        output_kinds: dict[str, Literal["stem", "derived"]] = {}
        # Every stem stays in aligned_stems (derived outputs read from it); only exported ones become files.
        export_set = set(spec.stems) if snapshot.export_stems is None else set(snapshot.export_stems)
        for stem_name in spec.stems:
            if stem_name not in export_set:
                continue
            outputs[stem_name] = aligned_stems[stem_name]
            output_kinds[stem_name] = "stem"

        derived_by_name = {d.name: d for d in spec.derived_outputs}
        for d_name in snapshot.derived_outputs_enabled:
            d_spec = derived_by_name[d_name]
            summed = np.zeros_like(model_mix, dtype=np.float32)
            for src in d_spec.sources:
                summed = summed + aligned_stems[src]
            outputs[d_name] = np.ascontiguousarray(model_mix - summed, dtype=np.float32)
            output_kinds[d_name] = "derived"

        # 9. Resample back to source_sr if SampleRateMode.SOURCE
        if export_sr != native_sr:
            _stage("exporting", f"Resampling outputs {native_sr} Hz -> {export_sr} Hz")
            for name, arr in list(outputs.items()):
                res_arr = resample_audio(arr, native_sr, export_sr)
                if snapshot.export_policy.sample_rate_mode == SampleRateMode.SOURCE:
                    diff_orig = abs(int(res_arr.shape[0]) - n_orig)
                    if diff_orig > 2:
                        raise PipelineError(
                            "OUTPUT_LENGTH_MISMATCH",
                            f"Resampled output {name!r} length {res_arr.shape[0]} differs from original {n_orig} by {diff_orig} > 2",
                            recoverable=False,
                        )
                    res_arr = _tail_align_1d_or_2d(res_arr, n_orig)
                outputs[name] = res_arr

        # 10. Downmix to mono after derived_outputs & final resampling when original audio was mono
        if original_mono and canonical_ch == 2:
            for name, arr in list(outputs.items()):
                outputs[name] = np.ascontiguousarray(
                    ((arr[:, 0] + arr[:, 1]) * np.float32(0.5))[:, None],
                    dtype=np.float32,
                )

        # 11. Global clipping check & linear attenuation across ALL outputs
        max_peak = 0.0
        for arr in outputs.values():
            if arr.size > 0:
                peak_val = float(np.max(np.abs(arr)))
                if peak_val > max_peak:
                    max_peak = peak_val

        attenuation_factor = 1.0
        if max_peak > 1.0:
            if snapshot.export_policy.clipping_policy == ClippingPolicy.LINEAR_ATTENUATE:
                attenuation_factor = 0.99 / max_peak
                scale = np.float32(attenuation_factor)
                for name, arr in list(outputs.items()):
                    outputs[name] = np.ascontiguousarray(arr * scale, dtype=np.float32)
            else:
                warnings.append(f"Output peak {max_peak:.3f} exceeds 1.0 (clipping_policy=warn_only)")

        if snapshot.export_policy.format == AudioExportFormat.MP3_320 and snapshot.derived_outputs_enabled:
            warnings.append("Lossy MP3 320kbps encoding does not preserve exact sample-level mixture_minus equality.")

        # 12. Stage exports + manifest.json under .staging-<job_id>.lock, then atomically commit to target_dir
        _stage("exporting", "Exporting separated tracks")
        target_dir = Path(snapshot.output_policy.target_dir)
        staging_dir = base_dir / f".staging-{snapshot.job_id}"
        staging_lock_path = base_dir / f".staging-{snapshot.job_id}.lock"

        export_format = snapshot.export_policy.format
        safe_stem = snapshot.output_policy.safe_track_stem
        exported_files: list[ExportedFileInfo] = []

        with ExclusiveFileLock(staging_lock_path, timeout_sec=10.0, cleanup_on_exit=True):
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            staging_dir.mkdir(parents=True, exist_ok=True)
            try:
                for out_name, arr in outputs.items():
                    kind = output_kinds[out_name]
                    base_name = f"{safe_stem}_{out_name}"
                    ch = 1 if arr.ndim == 1 else int(arr.shape[1])
                    data_to_write = arr[:, 0] if ch == 1 else arr
                    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
                    dur_samples = int(arr.shape[0])

                    if export_format == AudioExportFormat.MP3_320:
                        filename = f"{base_name}.mp3"
                        stage_path = staging_dir / filename
                        temp_wav = staging_dir / f"{base_name}.temp.wav"
                        sf.write(temp_wav, data_to_write, export_sr, subtype="FLOAT")
                        try:
                            _ = sp.run(
                                ["ffmpeg", "-y", "-i", str(temp_wav), "-b:a", "320k", str(stage_path)],
                                check=True,
                                stdout=sp.DEVNULL,
                                stderr=sp.DEVNULL,
                            )
                        except FileNotFoundError as exc:
                            raise PipelineError(
                                "FFMPEG_MISSING",
                                "FFmpeg is required for MP3 export.",
                                recoverable=False,
                            ) from exc
                        finally:
                            temp_wav.unlink(missing_ok=True)
                    elif export_format == AudioExportFormat.FLAC:
                        filename = f"{base_name}.flac"
                        stage_path = staging_dir / filename
                        sf.write(stage_path, data_to_write, export_sr, format="FLAC")
                    elif export_format == AudioExportFormat.WAV_16:
                        filename = f"{base_name}.wav"
                        stage_path = staging_dir / filename
                        sf.write(stage_path, data_to_write, export_sr, subtype="PCM_16")
                    elif export_format == AudioExportFormat.WAV_24:
                        filename = f"{base_name}.wav"
                        stage_path = staging_dir / filename
                        sf.write(stage_path, data_to_write, export_sr, subtype="PCM_24")
                    else:
                        filename = f"{base_name}.wav"
                        stage_path = staging_dir / filename
                        sf.write(stage_path, data_to_write, export_sr, subtype="FLOAT")

                    exported_files.append(
                        ExportedFileInfo(
                            stem=out_name,
                            kind=kind,
                            path=str(target_dir / filename),
                            format=export_format.value,
                            sample_rate=export_sr,
                            channels=ch,
                            duration_samples=dur_samples,
                            peak=peak,
                            size_bytes=int(stage_path.stat().st_size),
                        )
                    )

                manifest = PublishManifest(
                    schema_version=SCHEMA_VERSION,
                    job_id=snapshot.job_id,
                    committed_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    request_digest=snapshot.request_digest,
                    result_compat_digest=compat_digest,
                    spec_digest=snapshot.spec_digest,
                    model_id=spec.id,
                    revision=spec.revision,
                    resolved_device=resolved_device,
                    resolved_options=effective_resolved_options,
                    input_fingerprint=snapshot.input_fingerprint,
                    source_sample_rate=source_sr,
                    processing_sample_rate=native_sr,
                    export_sample_rate=export_sr,
                    attenuation_factor=attenuation_factor,
                    created_files=tuple(exported_files),
                    warnings=tuple(warnings),
                )

                manifest_stage_path = staging_dir / "manifest.json"
                with manifest_stage_path.open("w", encoding="utf-8") as mf:
                    _ = mf.write(json.dumps(manifest.to_dict(), indent=2, allow_nan=False))
                    mf.flush()
                    os.fsync(mf.fileno())

                if before_commit_hook is not None:
                    before_commit_hook(staging_dir)

                with ExclusiveFileLock(publish_lock_path, timeout_sec=15.0):
                    if target_dir.exists():
                        raise PipelineError(
                            "PUBLISH_CONFLICT",
                            f"Target output directory already exists: {target_dir}",
                            recoverable=False,
                        )
                    os.replace(staging_dir, target_dir)
            except Exception:
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
                raise

        return JobResult(
            job_id=snapshot.job_id,
            status="Finished",
            output_dir=str(target_dir),
            manifest_path=str(target_dir / "manifest.json"),
            resolved_device=resolved_device,
            resolved_options=effective_resolved_options,
            source_sample_rate=source_sr,
            processing_sample_rate=native_sr,
            export_sample_rate=export_sr,
            attenuation_factor=attenuation_factor,
            skipped_existing=False,
            reused_from_job_id=None,
            created_files=manifest.created_files,
            existing_files=(),
            warnings=manifest.warnings,
        )
