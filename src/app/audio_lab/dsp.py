"""CPU DSP audio transformations (classic clean-up steps + dispatch to mastering / add-on steps).

Runs inside the external Python runtime using ``numpy``, ``scipy``, ``soundfile``,
and ``soxr``. Every operation accepts stereo ``float32`` arrays ``(N, 2)`` and emits
finite, deterministic stereo ``float32`` arrays.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import scipy.signal
from numpy.typing import NDArray

from app.audio_engine.mixer import decode_audio_file, encode_audio_file
from app.audio_lab.analyzer import measure_loudness_bs1770, measure_true_peak_dbtp
from app.audio_lab.contracts import ADDON_DSP_OPERATIONS, DspStepSpec
from app.audio_lab.mastering import MasteringError, apply_mastering_step, is_mastering_op
from app.core.validation import ContractValidationError
from app.inference.protocol import AudioExportFormat

_SILENCE_FRAME_SEC = 0.010


class DspProcessingError(RuntimeError):
    """Structured DSP failure carrying an explicit error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code: str = code


@dataclass(frozen=True, slots=True)
class DspExecutionResult:
    output_path: Path
    sample_rate: int
    duration_sec: float
    peak_dbfs: float
    true_peak_dbtp: float
    integrated_lufs: float
    steps_applied: int
    input_integrated_lufs: float = -120.0


def _ensure_valid_stereo(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] != 2:
        raise DspProcessingError("DSP_INVALID_AUDIO", "Expected non-empty stereo (N, 2) float32 array")
    if not np.all(np.isfinite(arr)):
        raise DspProcessingError("DSP_NON_FINITE", "Input audio contains NaN or Inf values")
    return arr


def apply_trim_silence(
    audio: NDArray[np.float32],
    sample_rate: int,
    *,
    threshold_db: float = -50.0,
    pad_ms: float = 50.0,
    fade_ms: float = 15.0,
    mode: str = "both",
) -> NDArray[np.float32]:
    """Trims leading and/or trailing silence below ``threshold_db`` without losing active audio."""
    arr = _ensure_valid_stereo(audio)
    n = int(arr.shape[0])
    frame_len = max(1, round(_SILENCE_FRAME_SEC * sample_rate))
    n_frames = max(1, (n + frame_len - 1) // frame_len)
    mono_sq = np.mean(np.square(arr, dtype=np.float64), axis=1)
    thresh_sq = (10.0 ** (float(threshold_db) / 20.0)) ** 2

    active_indices: list[int] = []
    for idx in range(n_frames):
        s = idx * frame_len
        e = min(n, s + frame_len)
        if float(np.mean(mono_sq[s:e])) >= thresh_sq:
            active_indices.append(idx)

    if not active_indices:
        raise DspProcessingError(
            "DSP_ALL_SILENT",
            f"No samples exceeded {threshold_db:.1f} dBFS threshold; refusing to delete all audio.",
        )

    pad_samples = max(0, round(float(pad_ms) * 0.001 * sample_rate))
    start_sample = 0 if mode == "trailing" else max(0, active_indices[0] * frame_len - pad_samples)
    end_sample = n if mode == "leading" else min(n, (active_indices[-1] + 1) * frame_len + pad_samples)
    if end_sample <= start_sample:
        raise DspProcessingError("DSP_ALL_SILENT", "Trim window would leave an empty waveform.")

    out = np.array(arr[start_sample:end_sample], dtype=np.float32, copy=True)
    fade_samples = min(out.shape[0] // 2, max(0, round(float(fade_ms) * 0.001 * sample_rate)))
    if fade_samples > 1:
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)[:, np.newaxis]
        if mode in ("both", "leading") and start_sample > 0:
            out[:fade_samples] *= ramp
        if mode in ("both", "trailing") and end_sample < n:
            out[-fade_samples:] *= ramp[::-1]
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_loudness_normalize(
    audio: NDArray[np.float32],
    sample_rate: int,
    *,
    target_lufs: float = -14.0,
    true_peak_ceiling_dbtp: float = -1.0,
) -> NDArray[np.float32]:
    """Scales audio toward ``target_lufs`` capped strictly at ``true_peak_ceiling_dbtp``."""
    arr = _ensure_valid_stereo(audio)
    current_lufs, _, _ = measure_loudness_bs1770(arr, sample_rate)
    if current_lufs <= -115.0:
        raise DspProcessingError("DSP_ALL_SILENT", "Audio loudness is below -115 LUFS; cannot normalize silence.")

    desired_gain_db = float(target_lufs) - float(current_lufs)
    current_tp = measure_true_peak_dbtp(arr, sample_rate)
    if current_tp > -115.0:
        max_gain_db = float(true_peak_ceiling_dbtp) - float(current_tp)
        applied_gain_db = min(desired_gain_db, max_gain_db)
    else:
        applied_gain_db = desired_gain_db

    gain = float(10.0 ** (applied_gain_db / 20.0))
    if not math.isfinite(gain) or gain <= 0.0:
        raise DspProcessingError("DSP_NON_FINITE", f"Computed invalid gain {gain}")
    out = np.asarray(arr * gain, dtype=np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_highpass(
    audio: NDArray[np.float32],
    sample_rate: int,
    *,
    cutoff_hz: float = 30.0,
    remove_dc: bool = True,
) -> NDArray[np.float32]:
    """Applies zero-phase 4th-order Butterworth high-pass filter (+ optional DC removal)."""
    arr = _ensure_valid_stereo(audio)
    work = np.asarray(arr, dtype=np.float64)
    if remove_dc:
        work = work - np.mean(work, axis=0, keepdims=True)
    nyq = 0.5 * float(sample_rate)
    if float(cutoff_hz) >= nyq * 0.9:
        raise DspProcessingError(
            "DSP_INVALID_PARAM", f"High-pass cutoff {cutoff_hz} Hz is too close to Nyquist ({nyq} Hz)"
        )
    butter_fn = cast(object, scipy.signal.butter)
    sosfiltfilt_fn = cast(object, scipy.signal.sosfiltfilt)
    sosfilt_fn = cast(object, scipy.signal.sosfilt)
    sos = cast(
        NDArray[np.float64],
        butter_fn(4, float(cutoff_hz), btype="highpass", fs=float(sample_rate), output="sos"),  # type: ignore[operator]
    )
    # Short clips (< padlen) use lower padlen automatically.
    padlen = min(int(work.shape[0]) - 1, 3 * (2 * int(sos.shape[0]) + 1))
    if padlen > 0:
        filtered = cast(NDArray[np.float64], sosfiltfilt_fn(sos, work, axis=0, padlen=padlen))  # type: ignore[operator]
    else:
        filtered = cast(NDArray[np.float64], sosfilt_fn(sos, work, axis=0))  # type: ignore[operator]
    out: NDArray[np.float32] = np.asarray(filtered, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise DspProcessingError("DSP_NON_FINITE", "High-pass filter produced non-finite samples")
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_noise_gate(
    audio: NDArray[np.float32],
    sample_rate: int,
    *,
    threshold_db: float = -45.0,
    range_db: float = -24.0,
    attack_ms: float = 5.0,
    release_ms: float = 80.0,
) -> NDArray[np.float32]:
    """Applies a smooth RMS envelope noise gate with bounded attenuation ``range_db``."""
    arr = _ensure_valid_stereo(audio)
    n = int(arr.shape[0])
    # Short RMS window (10ms) for envelope detection.
    win = max(1, round(0.010 * sample_rate))
    mono_sq = np.mean(np.square(arr, dtype=np.float64), axis=1)
    kernel = np.ones((win,), dtype=np.float64) / float(win)
    env_rms = np.sqrt(np.maximum(0.0, np.convolve(mono_sq, kernel, mode="same")))

    thresh_lin = float(10.0 ** (float(threshold_db) / 20.0))
    floor_gain = float(10.0 ** (float(range_db) / 20.0))
    target_gain = np.where(env_rms >= thresh_lin, 1.0, floor_gain)

    att_coeff = math.exp(-1.0 / max(1.0, float(attack_ms) * 0.001 * sample_rate))
    rel_coeff = math.exp(-1.0 / max(1.0, float(release_ms) * 0.001 * sample_rate))

    # Downsample gain envelope to 2ms control blocks for fast O(N) smoothing in pure numpy/python.
    ctrl_step = max(1, round(0.002 * sample_rate))
    n_ctrl = max(1, (n + ctrl_step - 1) // ctrl_step)
    att_block = att_coeff**ctrl_step
    rel_block = rel_coeff**ctrl_step

    ctrl_gain = np.empty((n_ctrl,), dtype=np.float64)
    cur = float(target_gain[0]) if n > 0 else 1.0
    for b in range(n_ctrl):
        s = b * ctrl_step
        e = min(n, s + ctrl_step)
        tgt = float(np.max(target_gain[s:e]))
        coeff = att_block if tgt > cur else rel_block
        cur = coeff * cur + (1.0 - coeff) * tgt
        ctrl_gain[b] = cur

    sample_idx = np.arange(n, dtype=np.float64) / float(ctrl_step)
    gain_curve = np.interp(sample_idx, np.arange(n_ctrl, dtype=np.float64), ctrl_gain).astype(np.float32)
    out = np.asarray(arr * gain_curve[:, np.newaxis], dtype=np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_dsp_step(audio: NDArray[np.float32], sample_rate: int, step: DspStepSpec) -> NDArray[np.float32]:
    """Dispatches a validated DspStepSpec onto stereo float32 audio."""
    p = step.params
    if step.operation == "trim_silence":
        return apply_trim_silence(
            audio,
            sample_rate,
            threshold_db=float(p["threshold_db"]),
            pad_ms=float(p["pad_ms"]),
            fade_ms=float(p["fade_ms"]),
            mode=str(p["mode"]),
        )
    if step.operation == "loudness_normalize":
        return apply_loudness_normalize(
            audio,
            sample_rate,
            target_lufs=float(p["target_lufs"]),
            true_peak_ceiling_dbtp=float(p["true_peak_ceiling_dbtp"]),
        )
    if step.operation == "highpass":
        return apply_highpass(
            audio,
            sample_rate,
            cutoff_hz=float(p["cutoff_hz"]),
            remove_dc=bool(p["remove_dc"]),
        )
    if step.operation == "noise_gate":
        return apply_noise_gate(
            audio,
            sample_rate,
            threshold_db=float(p["threshold_db"]),
            range_db=float(p["range_db"]),
            attack_ms=float(p["attack_ms"]),
            release_ms=float(p["release_ms"]),
        )
    if is_mastering_op(step.operation):
        try:
            return apply_mastering_step(_ensure_valid_stereo(audio), sample_rate, step.operation, p)
        except MasteringError as exc:
            raise DspProcessingError(exc.code, str(exc)) from exc
    if step.operation in ADDON_DSP_OPERATIONS:
        from app.models.addons import run_addon_dsp_step

        try:
            return run_addon_dsp_step(_ensure_valid_stereo(audio), sample_rate, step)
        except RuntimeError as exc:
            raise DspProcessingError(str(getattr(exc, "code", "ADDON_FAILED")), str(exc)) from exc
    raise ContractValidationError("INVALID_VALUE", f"Unsupported DSP operation: {step.operation!r}")


def run_dsp_pipeline(
    input_path: Path,
    steps: Sequence[DspStepSpec],
    output_path: Path,
    *,
    export_format: AudioExportFormat = AudioExportFormat.WAV_24,
) -> DspExecutionResult:
    """Decodes ``input_path``, executes DSP steps sequentially, and atomically writes ``output_path``."""
    resolved_in = input_path.resolve()
    if not resolved_in.is_file():
        raise FileNotFoundError(f"Input audio not found: {resolved_in}")
    if not steps:
        raise DspProcessingError("DSP_NO_STEPS", "At least one DspStepSpec is required")

    audio, sr = decode_audio_file(resolved_in)
    input_lufs, _, _ = measure_loudness_bs1770(audio, sr)
    for step in steps:
        audio = apply_dsp_step(audio, sr, step)

    peak_lin = float(np.max(np.abs(audio)))
    peak_dbfs = -120.0 if peak_lin <= 0.0 else max(-120.0, 20.0 * math.log10(peak_lin))
    tp_dbtp = measure_true_peak_dbtp(audio, sr)
    lufs, _, _ = measure_loudness_bs1770(audio, sr)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.stem}.dsp_tmp{output_path.suffix}")
    try:
        encode_audio_file(audio, sr, tmp_path, export_format)
        os.replace(tmp_path, output_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return DspExecutionResult(
        output_path=output_path,
        sample_rate=int(sr),
        duration_sec=round(float(audio.shape[0]) / float(sr), 3),
        peak_dbfs=round(peak_dbfs, 2),
        true_peak_dbtp=round(tp_dbtp, 2),
        integrated_lufs=round(lufs, 2),
        steps_applied=len(steps),
        input_integrated_lufs=round(input_lufs, 2),
    )


@dataclass(frozen=True, slots=True)
class StemMasterResult:
    master: DspExecutionResult
    processed_stems: dict[str, Path]


def _write_atomic(audio: NDArray[np.float32], sr: int, path: Path, export_format: AudioExportFormat) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.dsp_tmp{path.suffix}")
    try:
        encode_audio_file(audio, sr, tmp, export_format)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def run_stem_master_pipeline(
    stems: Mapping[str, Path],
    stem_steps: Mapping[str, Sequence[DspStepSpec]],
    bus_steps: Sequence[DspStepSpec],
    output_path: Path,
    *,
    export_format: AudioExportFormat = AudioExportFormat.WAV_24,
    processed_dir: Path | None = None,
    original_path: Path | None = None,
) -> StemMasterResult:
    """Processes every stem with its own chain, sums them and runs the master-bus chain on the sum."""
    if not stems:
        raise DspProcessingError("DSP_NO_STEPS", "Stem mastering needs at least one stem")
    from app.audio_engine.mixer import resample_stereo

    mix: NDArray[np.float64] | None = None
    sr_out = 0
    processed: dict[str, Path] = {}
    for name, path in stems.items():
        audio, sr = decode_audio_file(path.resolve())
        if sr_out == 0:
            sr_out = sr
        elif sr != sr_out:
            audio = resample_stereo(audio, sr, sr_out)
        for step in stem_steps.get(name, ()):
            audio = apply_dsp_step(audio, sr_out, step)
        if processed_dir is not None:
            dst = processed_dir / f"{output_path.stem}__{name}.wav"
            _write_atomic(audio, sr_out, dst, AudioExportFormat.WAV_32_FLOAT)
            processed[name] = dst
        if mix is None:
            mix = np.asarray(audio, dtype=np.float64)
        else:
            n = max(mix.shape[0], audio.shape[0])
            grown = np.zeros((n, 2), dtype=np.float64)
            grown[: mix.shape[0]] += mix
            grown[: audio.shape[0]] += audio
            mix = grown
    assert mix is not None
    bus = np.ascontiguousarray(mix, dtype=np.float32)
    for step in bus_steps:
        bus = apply_dsp_step(bus, sr_out, step)

    peak_lin = float(np.max(np.abs(bus)))
    peak_dbfs = -120.0 if peak_lin <= 0.0 else max(-120.0, 20.0 * math.log10(peak_lin))
    _write_atomic(bus, sr_out, output_path, export_format)
    lufs, _, _ = measure_loudness_bs1770(bus, sr_out)
    input_lufs = -120.0
    if original_path is not None and original_path.is_file():
        orig_audio, orig_sr = decode_audio_file(original_path.resolve())
        input_lufs, _, _ = measure_loudness_bs1770(orig_audio, orig_sr)
    master = DspExecutionResult(
        output_path=output_path,
        sample_rate=int(sr_out),
        duration_sec=round(float(bus.shape[0]) / float(sr_out), 3),
        peak_dbfs=round(peak_dbfs, 2),
        true_peak_dbtp=round(measure_true_peak_dbtp(bus, sr_out), 2),
        integrated_lufs=round(lufs, 2),
        steps_applied=len(bus_steps) + sum(len(v) for v in stem_steps.values()),
        input_integrated_lufs=round(input_lufs, 2),
    )
    return StemMasterResult(master=master, processed_stems=processed)
