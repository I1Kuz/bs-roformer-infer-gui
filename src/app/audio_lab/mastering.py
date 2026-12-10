"""Mastering DSP for AI Audio Lab (runs inside the external runtime: numpy / scipy / soxr).

Every processor takes stereo ``float32`` ``(N, 2)`` audio, works in ``float64`` internally and
returns finite stereo ``float32``. Gain envelopes are computed at control rate (blocks of a few
samples) so long files stay fast without per-sample Python loops.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import cast

import numpy as np
import scipy.ndimage
import scipy.signal
import soxr
from numpy.typing import NDArray

from app.audio_engine.mixer import decode_audio_file, resample_stereo
from app.audio_lab.analyzer import average_spectrum, measure_loudness_bs1770, measure_true_peak_dbtp

F64 = NDArray[np.float64]
F32 = NDArray[np.float32]

TRUE_PEAK_TOLERANCE_DB = 0.05


class MasteringError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code: str = code


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _finish(x: F64) -> F32:
    out = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if not np.all(np.isfinite(out)):
        raise MasteringError("DSP_NON_FINITE", "Mastering step produced non-finite samples")
    return out


# ---------------------------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------------------------


def _rbj_sos(kind: str, freq: float, sr: int, gain_db: float = 0.0, q: float = 0.707) -> F64:
    """RBJ cookbook biquad as one SOS row: kind in {peak, lowshelf, highshelf}."""
    nyq = 0.5 * sr
    f = min(max(freq, 10.0), nyq * 0.95)
    a_gain = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f / sr
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * q)
    if kind == "peak":
        b = (1 + alpha * a_gain, -2 * cw, 1 - alpha * a_gain)
        a = (1 + alpha / a_gain, -2 * cw, 1 - alpha / a_gain)
    else:
        sq = 2.0 * math.sqrt(a_gain) * alpha
        if kind == "lowshelf":
            b = (
                a_gain * ((a_gain + 1) - (a_gain - 1) * cw + sq),
                2 * a_gain * ((a_gain - 1) - (a_gain + 1) * cw),
                a_gain * ((a_gain + 1) - (a_gain - 1) * cw - sq),
            )
            a = ((a_gain + 1) + (a_gain - 1) * cw + sq, -2 * ((a_gain - 1) + (a_gain + 1) * cw), (a_gain + 1) + (a_gain - 1) * cw - sq)
        else:
            b = (
                a_gain * ((a_gain + 1) + (a_gain - 1) * cw + sq),
                -2 * a_gain * ((a_gain - 1) + (a_gain + 1) * cw),
                a_gain * ((a_gain + 1) + (a_gain - 1) * cw - sq),
            )
            a = ((a_gain + 1) - (a_gain - 1) * cw + sq, 2 * ((a_gain - 1) - (a_gain + 1) * cw), (a_gain + 1) - (a_gain - 1) * cw - sq)
    a0 = a[0]
    return np.array([[b[0] / a0, b[1] / a0, b[2] / a0, 1.0, a[1] / a0, a[2] / a0]], dtype=np.float64)


def _sosfilt(sos: F64, x: F64) -> F64:
    fn = cast(object, scipy.signal.sosfilt)
    return np.asarray(fn(sos, x, axis=0), dtype=np.float64)  # type: ignore[operator]


def _butter_sos(order: int, freq: float | tuple[float, float], btype: str, sr: int) -> F64:
    fn = cast(object, scipy.signal.butter)
    return np.asarray(fn(order, freq, btype=btype, fs=float(sr), output="sos"), dtype=np.float64)  # type: ignore[operator]


def lr4_split(x: F64, freq: float, sr: int) -> tuple[F64, F64]:
    """Linkwitz-Riley 24 dB/oct crossover: low + high sum to an all-pass (flat magnitude)."""
    f = min(max(freq, 20.0), 0.45 * sr)
    lp = _butter_sos(2, f, "lowpass", sr)
    hp = _butter_sos(2, f, "highpass", sr)
    low = _sosfilt(lp, _sosfilt(lp, x))
    high = _sosfilt(hp, _sosfilt(hp, x))
    return low, high


def _to_ms(x: F64) -> tuple[F64, F64]:
    return 0.5 * (x[:, 0] + x[:, 1]), 0.5 * (x[:, 0] - x[:, 1])


def _from_ms(mid: F64, side: F64) -> F64:
    return np.stack([mid + side, mid - side], axis=1)


def _side_highpass(mid: F64, side: F64, freq: float, sr: int) -> tuple[F64, F64]:
    """Removes the side signal below ``freq`` (LR4). The LR4 high band carries the crossover's all-pass
    phase, so the mid goes through the same all-pass (low + high) to keep M/S phase-coherent."""
    _low, side_hi = lr4_split(side, freq, sr)
    mid_lo, mid_hi = lr4_split(mid, freq, sr)
    return mid_lo + mid_hi, side_hi


def apply_master_eq(audio: F32, sr: int, p: Mapping[str, object]) -> F32:
    x = np.asarray(audio, dtype=np.float64)
    sections: list[F64] = []

    def add(kind: str, freq: float, gain: float, q: float) -> None:
        if abs(gain) >= 0.01:
            sections.append(_rbj_sos(kind, freq, sr, gain, q))

    add("lowshelf", float(cast(float, p["low_shelf_hz"])), float(cast(float, p["low_shelf_db"])), 0.707)
    add("peak", float(cast(float, p["low_mid_hz"])), float(cast(float, p["low_mid_db"])), 0.9)
    add("peak", float(cast(float, p["high_mid_hz"])), float(cast(float, p["high_mid_db"])), 0.9)
    add("highshelf", float(cast(float, p["high_shelf_hz"])), float(cast(float, p["high_shelf_db"])), 0.707)
    tilt = float(cast(float, p["tilt_db"]))
    if abs(tilt) >= 0.01:  # gentle tilt pivoting at 1 kHz
        sections.append(_rbj_sos("lowshelf", 1000.0, sr, -tilt / 2.0, 0.5))
        sections.append(_rbj_sos("highshelf", 1000.0, sr, tilt / 2.0, 0.5))
    sos = np.concatenate(sections, axis=0) if sections else None

    side_cut = float(cast(float, p["side_low_cut_hz"]))
    side_boost = float(cast(float, p["side_high_boost_db"]))
    ms_mode = bool(p["ms_mode"])
    if not ms_mode and side_cut <= 0.0 and abs(side_boost) < 0.01:
        return _finish(_sosfilt(sos, x) if sos is not None else x)

    mid, side = _to_ms(x)
    if sos is not None:
        if ms_mode:
            mid = _sosfilt(sos, mid)
        else:
            mid = _sosfilt(sos, mid)
            side = _sosfilt(sos, side)
    if side_cut > 0.0:
        mid, side = _side_highpass(mid, side, side_cut, sr)
    if abs(side_boost) >= 0.01:
        side = _sosfilt(_rbj_sos("highshelf", 8000.0, sr, side_boost, 0.707), side)
    return _finish(_from_ms(mid, side))


# ---------------------------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------------------------


def _block_peak_db(detector: F64, block: int) -> F64:
    n = detector.shape[0]
    n_blocks = (n + block - 1) // block
    padded = np.zeros((n_blocks * block,), dtype=np.float64)
    padded[:n] = detector
    peaks = np.max(padded.reshape(n_blocks, block), axis=1)
    return 20.0 * np.log10(np.maximum(peaks, 1e-9))


def _static_gain_db(level_db: F64, threshold: float, ratio: float, knee: float) -> F64:
    """Downward compressor transfer curve (gain reduction in dB, <= 0) with a soft knee."""
    over = level_db - threshold
    slope = 1.0 / ratio - 1.0
    gr = np.zeros_like(level_db)
    if knee > 0.0:
        in_knee = np.abs(over) <= knee / 2.0
        gr = np.where(in_knee, slope * (over + knee / 2.0) ** 2 / (2.0 * knee), gr)
        gr = np.where(over > knee / 2.0, slope * over, gr)
    else:
        gr = np.where(over > 0.0, slope * over, gr)
    return gr


def _smooth_gr(gr_db: F64, block: int, sr: int, attack_ms: float, release_ms: float) -> F64:
    """Attack/release ballistics on a control-rate gain-reduction curve (dB)."""
    att = math.exp(-block / max(1.0, attack_ms * 0.001 * sr))
    rel = math.exp(-block / max(1.0, release_ms * 0.001 * sr))
    out = np.empty_like(gr_db)
    cur = 0.0
    for i, target in enumerate(gr_db.tolist()):
        coeff = att if target < cur else rel
        cur = coeff * cur + (1.0 - coeff) * target
        out[i] = cur
    return out


def _expand(ctrl: F64, block: int, n: int) -> F64:
    centers = (np.arange(ctrl.shape[0], dtype=np.float64) + 0.5) * block
    return np.interp(np.arange(n, dtype=np.float64), centers, ctrl)


def compressor_gain_db(
    x: F64,
    sr: int,
    *,
    threshold_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
    knee_db: float,
    detector: F64 | None = None,
) -> F64:
    """Linked-stereo gain reduction curve (dB per sample)."""
    det = detector if detector is not None else np.max(np.abs(x), axis=1)
    block = max(1, round(sr * 0.0005))
    level = _block_peak_db(det, block)
    gr = _static_gain_db(level, threshold_db, ratio, knee_db)
    return _expand(_smooth_gr(gr, block, sr, attack_ms, release_ms), block, x.shape[0])


def apply_compressor(audio: F32, sr: int, p: Mapping[str, object]) -> F32:
    x = np.asarray(audio, dtype=np.float64)
    gr = compressor_gain_db(
        x,
        sr,
        threshold_db=float(cast(float, p["threshold_db"])),
        ratio=float(cast(float, p["ratio"])),
        attack_ms=float(cast(float, p["attack_ms"])),
        release_ms=float(cast(float, p["release_ms"])),
        knee_db=float(cast(float, p["knee_db"])),
    )
    wet = x * (10.0 ** ((gr + float(cast(float, p["makeup_db"]))) / 20.0))[:, np.newaxis]
    mix = float(cast(float, p["mix"]))
    return _finish(wet * mix + x * (1.0 - mix))


def split_three_bands(x: F64, sr: int, f_low: float, f_high: float) -> tuple[F64, F64, F64]:
    """Phase-coherent 3-band LR4 split: low + mid + high reconstructs an all-pass of the input."""
    low, rest = lr4_split(x, f_low, sr)
    mid, high = lr4_split(rest, f_high, sr)
    low_a, low_b = lr4_split(low, f_high, sr)  # all-pass the low band through the 2nd crossover
    return low_a + low_b, mid, high


def apply_multiband_compressor(audio: F32, sr: int, p: Mapping[str, object]) -> F32:
    x = np.asarray(audio, dtype=np.float64)
    bands = split_three_bands(x, sr, float(cast(float, p["low_xover_hz"])), float(cast(float, p["high_xover_hz"])))
    att = float(cast(float, p["attack_ms"]))
    rel = float(cast(float, p["release_ms"]))
    out = np.zeros_like(x)
    for band, name in zip(bands, ("low", "mid", "high"), strict=True):
        ratio = float(cast(float, p[f"{name}_ratio"]))
        if ratio <= 1.0:
            out += band
            continue
        gr = compressor_gain_db(
            band,
            sr,
            threshold_db=float(cast(float, p[f"{name}_threshold_db"])),
            ratio=ratio,
            attack_ms=att * (2.0 if name == "low" else 1.0),
            release_ms=rel * (1.5 if name == "low" else 1.0),
            knee_db=6.0,
        )
        out += band * (10.0 ** (gr / 20.0))[:, np.newaxis]
    return _finish(out * _db_to_lin(float(cast(float, p["makeup_db"]))))


def apply_deesser(audio: F32, sr: int, p: Mapping[str, object]) -> F32:
    """Split-band de-esser: only the sibilance band (centre +/- half an octave) is attenuated."""
    x = np.asarray(audio, dtype=np.float64)
    center = min(float(cast(float, p["center_hz"])), 0.4 * sr)
    lo = center / math.sqrt(2.0)
    hi = min(center * math.sqrt(2.0), 0.45 * sr)
    band = _sosfilt(_butter_sos(2, (lo, hi), "bandpass", sr), x)
    if bool(p["listen_sibilance"]):
        return _finish(band)
    max_red = float(cast(float, p["max_reduction_db"]))
    gr = compressor_gain_db(
        band,
        sr,
        threshold_db=float(cast(float, p["threshold_db"])),
        ratio=8.0,
        attack_ms=1.0,
        release_ms=60.0,
        knee_db=3.0,
    )
    gr = np.maximum(gr, max_red)
    gain = 10.0 ** (gr / 20.0)
    return _finish(x - band * (1.0 - gain)[:, np.newaxis])


def _oversample(x: F64, sr: int, factor: int) -> F64:
    return np.asarray(soxr.resample(x, float(sr), float(sr * factor), quality="VHQ"), dtype=np.float64)


def _downsample(x: F64, sr: int, factor: int, n: int) -> F64:
    y = np.asarray(soxr.resample(x, float(sr * factor), float(sr), quality="VHQ"), dtype=np.float64)
    if y.shape[0] >= n:
        return y[:n]
    return np.concatenate([y, np.zeros((n - y.shape[0], y.shape[1]), dtype=np.float64)], axis=0)


def _soft_clip(u: F64) -> F64:
    # Cubic soft clip with unity small-signal slope, saturating smoothly at |1.0| (at |u| = 1.5).
    c = np.clip(u, -1.5, 1.5)
    return c - (4.0 / 27.0) * c**3


def apply_saturator(audio: F32, sr: int, p: Mapping[str, object]) -> F32:
    x = np.asarray(audio, dtype=np.float64)
    drive = _db_to_lin(float(cast(float, p["drive_db"])))
    factor = int(cast(int, p["oversample"]))
    up = _oversample(x, sr, factor)
    shaped = np.tanh(up * drive) if str(p["mode"]) == "tape_tanh" else _soft_clip(up * drive)
    wet = _downsample(shaped / drive, sr, factor, x.shape[0])
    mix = float(cast(float, p["mix"]))
    return _finish(wet * mix + x * (1.0 - mix))


def apply_stereo_imager(audio: F32, sr: int, p: Mapping[str, object]) -> F32:
    x = np.asarray(audio, dtype=np.float64)
    mid, side = _to_ms(x)
    side = side * float(cast(float, p["width"]))
    mono_bass = float(cast(float, p["mono_bass_hz"]))
    if mono_bass > 0.0:
        mid, side = _side_highpass(mid, side, mono_bass, sr)
    return _finish(_from_ms(mid, side))


# ---------------------------------------------------------------------------------------------
# True-peak limiter
# ---------------------------------------------------------------------------------------------


def _oversampled_peak_envelope(x: F64, sr: int, factor: int) -> F64:
    """Per-sample max |x| of the ``factor``x oversampled signal (linked across channels), chunked."""
    n = x.shape[0]
    env = np.empty((n,), dtype=np.float64)
    chunk = max(4096, sr * 8)
    pad = 64
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        c0 = max(0, start - pad)
        c1 = min(n, stop + pad)
        up = np.asarray(soxr.resample(x[c0:c1], float(sr), float(sr * factor), quality="VHQ"), dtype=np.float64)
        mags = np.max(np.abs(up), axis=1)
        need = (c1 - c0) * factor
        if mags.shape[0] < need:
            mags = np.concatenate([mags, np.zeros((need - mags.shape[0],), dtype=np.float64)])
        per = np.max(mags[:need].reshape(c1 - c0, factor), axis=1)
        # A sample's gain also shapes its neighbours' inter-sample peaks: widen by one sample.
        per = np.maximum(per, np.concatenate([per[1:], per[-1:]]))
        per = np.maximum(per, np.concatenate([per[:1], per[:-1]]))
        env[start:stop] = per[start - c0 : start - c0 + (stop - start)]
    return np.maximum(env, np.max(np.abs(x), axis=1))


def _limiter_gain(env: F64, ceiling: float, sr: int, lookahead_ms: float, release_ms: float) -> F64:
    n = env.shape[0]
    required = np.minimum(1.0, ceiling / np.maximum(env, 1e-12))
    look = max(1, round(lookahead_ms * 0.001 * sr))
    # Forward-looking minimum over the look-ahead window: g_fwd[n] = min(required[n : n + look]).
    min_filter = cast(object, scipy.ndimage.minimum_filter1d)
    fwd_raw = cast(F64, min_filter(required, size=look, origin=-(look // 2), mode="nearest"))  # type: ignore[operator]
    fwd: F64 = np.minimum(np.asarray(fwd_raw, dtype=np.float64), required)
    block = 16
    n_blocks = (n + block - 1) // block
    padded = np.ones((n_blocks * block,), dtype=np.float64)
    padded[:n] = fwd
    block_min = np.min(padded.reshape(n_blocks, block), axis=1)
    rel = math.exp(-block / max(1.0, release_ms * 0.001 * sr))
    released = np.empty_like(block_min)
    cur = 1.0
    for i, target in enumerate(block_min.tolist()):
        cur = target if target < cur else rel * cur + (1.0 - rel) * target
        released[i] = cur
    stepped = np.repeat(released, block)[:n]
    # Backward moving average over the look-ahead turns steps into smooth ramps while every
    # averaged value is still <= the gain required at the current sample.
    csum = np.concatenate([np.zeros((1,), dtype=np.float64), np.cumsum(stepped)])
    idx: NDArray[np.int64] = np.arange(n, dtype=np.int64)
    lo: NDArray[np.int64] = np.maximum(0, idx - look + 1)
    smoothed: F64 = (csum[idx + 1] - csum[lo]) / (idx + 1 - lo).astype(np.float64)
    return np.minimum(smoothed, fwd)


def true_peak_limit(audio: F32, sr: int, *, ceiling_dbtp: float, lookahead_ms: float = 5.0, release_ms: float = 80.0, oversample: int = 4) -> F32:
    """Brick-wall limiter guaranteeing true peak <= ceiling + 0.05 dB (verified, re-run if needed)."""
    x = np.asarray(audio, dtype=np.float64)
    target = ceiling_dbtp
    out = x
    for _ in range(4):
        env = _oversampled_peak_envelope(out, sr, oversample)
        gain = _limiter_gain(env, _db_to_lin(target), sr, lookahead_ms, release_ms)
        out = out * gain[:, np.newaxis]
        tp = measure_true_peak_dbtp(out.astype(np.float32), sr, oversample=4)
        if tp <= ceiling_dbtp + TRUE_PEAK_TOLERANCE_DB:
            return _finish(out)
        target -= tp - ceiling_dbtp + 0.02
    # Final safety: plain gain so the invariant always holds.
    tp = measure_true_peak_dbtp(out.astype(np.float32), sr, oversample=4)
    return _finish(out * _db_to_lin(min(0.0, ceiling_dbtp - tp)))


def apply_true_peak_limiter(audio: F32, sr: int, p: Mapping[str, object]) -> F32:
    x = np.asarray(audio, dtype=np.float32)
    ceiling = float(cast(float, p["ceiling_dbtp"]))
    if "target_lufs" in p:
        current, _st, _lra = measure_loudness_bs1770(x, sr)
        if current <= -70.0:
            raise MasteringError("DSP_ALL_SILENT", "Audio is too quiet to reach a loudness target")
        x = np.asarray(x * _db_to_lin(float(cast(float, p["target_lufs"])) - current), dtype=np.float32)
    out = true_peak_limit(
        x,
        sr,
        ceiling_dbtp=ceiling,
        lookahead_ms=float(cast(float, p["lookahead_ms"])),
        release_ms=float(cast(float, p["release_ms"])),
        oversample=int(cast(int, p["oversample"])),
    )
    if "target_lufs" in p:
        # Limiting lowers loudness; re-drive the limiter from the pre-limit signal until the result
        # converges on the target (each pass is still bounded by the true-peak ceiling).
        target = float(cast(float, p["target_lufs"]))
        drive_db = 0.0
        for _ in range(4):
            achieved, _st, _lra = measure_loudness_bs1770(out, sr)
            short = target - achieved
            if abs(short) <= 0.15 or not -6.0 < short < 6.0:
                break
            drive_db += short
            out = true_peak_limit(
                np.asarray(x * _db_to_lin(drive_db), dtype=np.float32),
                sr,
                ceiling_dbtp=ceiling,
                lookahead_ms=float(cast(float, p["lookahead_ms"])),
                release_ms=float(cast(float, p["release_ms"])),
                oversample=int(cast(int, p["oversample"])),
            )
    return out


# ---------------------------------------------------------------------------------------------
# Utility steps
# ---------------------------------------------------------------------------------------------


def _fade_curve(t: F64, curve: str) -> F64:
    if curve == "linear":
        return t
    if curve == "s_curve":
        return 0.5 - 0.5 * np.cos(np.pi * t)
    return np.sin(0.5 * np.pi * t)


def apply_fade(audio: F32, sr: int, p: Mapping[str, object]) -> F32:
    x = np.array(audio, dtype=np.float64, copy=True)
    n = x.shape[0]
    curve = str(p["curve"])
    fin = min(n, round(float(cast(float, p["fade_in_ms"])) * 0.001 * sr))
    fout = min(n, round(float(cast(float, p["fade_out_ms"])) * 0.001 * sr))
    if fin > 1:
        x[:fin] *= _fade_curve(np.linspace(0.0, 1.0, fin), curve)[:, np.newaxis]
    if fout > 1:
        x[n - fout :] *= _fade_curve(np.linspace(1.0, 0.0, fout), curve)[:, np.newaxis]
    return _finish(x)


def apply_dither(audio: F32, sr: int, p: Mapping[str, object]) -> F32:
    """TPDF dither of +/-1 LSB at the target bit depth (place last, before a fixed-point export)."""
    del sr
    x = np.asarray(audio, dtype=np.float64)
    lsb = 2.0 ** (1 - int(cast(int, p["bits"])))
    rng = np.random.default_rng(int(cast(int, p["seed"])))
    noise = (rng.random(x.shape) - rng.random(x.shape)) * lsb
    return _finish(x + noise)


# ---------------------------------------------------------------------------------------------
# Reference mastering (built-in, no add-on needed)
# ---------------------------------------------------------------------------------------------

_REF_BINS = 32
_REF_FIR = 4097


def _log_band_levels(freqs: F64, psd: F64, edges: F64) -> F64:
    out = np.empty((edges.shape[0] - 1,), dtype=np.float64)
    for i in range(out.shape[0]):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        out[i] = 10.0 * math.log10(float(np.mean(psd[mask])) + 1e-20) if np.any(mask) else float("nan")
    return out


def reference_eq_curve(target: F32, reference: F32, sr: int, *, strength: float, max_boost_db: float) -> tuple[F64, F64]:
    """Returns (band centre frequencies, smoothed correction in dB) mapping target -> reference tonality."""
    hi = min(20000.0, 0.45 * sr)
    edges = np.geomspace(20.0, hi, _REF_BINS + 1)
    f_t, p_t = average_spectrum(target, sr)
    f_r, p_r = average_spectrum(reference, sr)
    lt = _log_band_levels(f_t, p_t, edges)
    lr = _log_band_levels(f_r, p_r, edges)
    # Compare shape, not level: normalise both curves to their mean.
    valid = np.isfinite(lt) & np.isfinite(lr)
    diff = np.zeros_like(lt)
    if np.any(valid):
        diff[valid] = (lr[valid] - float(np.mean(lr[valid]))) - (lt[valid] - float(np.mean(lt[valid])))
    smooth = np.convolve(np.pad(diff, 1, mode="edge"), np.array([0.25, 0.5, 0.25]), mode="valid")
    curve = np.clip(smooth * strength, -max_boost_db, max_boost_db)
    centers = np.sqrt(edges[:-1] * edges[1:])
    return centers, curve


def _fir_from_curve(centers: F64, curve_db: F64, sr: int) -> F64:
    n_fft = _REF_FIR - 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    logf = np.log(np.maximum(freqs, 1.0))
    gains_db = np.interp(logf, np.log(centers), curve_db, left=float(curve_db[0]), right=float(curve_db[-1]))
    mag = 10.0 ** (gains_db / 20.0)
    impulse = np.fft.irfft(mag, n=n_fft)
    impulse = np.roll(impulse, n_fft // 2)
    fir = np.zeros((_REF_FIR,), dtype=np.float64)
    fir[:n_fft] = impulse
    return fir * np.hanning(_REF_FIR)


def apply_reference_master(audio: F32, sr: int, p: Mapping[str, object]) -> F32:
    from pathlib import Path

    ref_path = Path(str(p["reference_path"]))
    if not ref_path.is_file():
        raise MasteringError("REFERENCE_NOT_FOUND", f"Reference track not found: {ref_path}")
    ref_audio, ref_sr = decode_audio_file(ref_path)
    if ref_sr != sr:
        ref_audio = resample_stereo(ref_audio, ref_sr, sr)
    x = np.asarray(audio, dtype=np.float64)

    eq_strength = float(cast(float, p["eq_strength"]))
    if eq_strength > 0.0:
        max_boost = float(cast(float, p["max_eq_boost_db"]))
        conv = cast(object, scipy.signal.oaconvolve)
        delay = (_REF_FIR - 1) // 2

        def _apply(sig: F64, centers: F64, curve: F64) -> F64:
            fir = _fir_from_curve(centers, curve, sr)
            filtered = np.asarray(conv(sig, fir[:, np.newaxis], mode="full", axes=0), dtype=np.float64)  # type: ignore[operator]
            return filtered[delay : delay + sig.shape[0]]

        # Pass 1 applies the (capped) target correction; pass 2 removes what the smoothed FIR missed.
        centers, full = reference_eq_curve(audio, ref_audio, sr, strength=1.0, max_boost_db=60.0)
        target = np.clip(full * eq_strength, -max_boost, max_boost)
        x1 = _apply(x, centers, target)
        _c, residual = reference_eq_curve(x1.astype(np.float32), ref_audio, sr, strength=1.0, max_boost_db=60.0)
        achieved = full - residual
        extra = np.clip(target - achieved, -max_boost / 2.0, max_boost / 2.0)
        x = _apply(x1, centers, extra) if float(np.max(np.abs(extra))) > 0.25 else x1

    stereo_strength = float(cast(float, p["stereo_strength"]))
    if stereo_strength > 0.0:
        from app.audio_lab.analyzer import measure_stereo_image

        _c, w_t = measure_stereo_image(x.astype(np.float32))
        _c2, w_r = measure_stereo_image(ref_audio)
        if w_t > 1e-3:
            scale = float(np.clip((w_r / w_t) ** stereo_strength, 0.5, 1.6))
            mid, side = _to_ms(x)
            x = _from_ms(mid, side * scale)

    ceiling = float(cast(float, p["ceiling_dbtp"]))
    loud_strength = float(cast(float, p["loudness_strength"]))
    if loud_strength > 0.0:
        cur, _st, _lra = measure_loudness_bs1770(x.astype(np.float32), sr)
        ref_l, _st2, _lra2 = measure_loudness_bs1770(ref_audio, sr)
        if cur > -70.0 and ref_l > -70.0:
            x = x * _db_to_lin((ref_l - cur) * loud_strength)
    return true_peak_limit(x.astype(np.float32), sr, ceiling_dbtp=ceiling)


_DISPATCH = {
    "master_eq": apply_master_eq,
    "compressor": apply_compressor,
    "multiband_compressor": apply_multiband_compressor,
    "deesser": apply_deesser,
    "saturator": apply_saturator,
    "stereo_imager": apply_stereo_imager,
    "true_peak_limiter": apply_true_peak_limiter,
    "fade": apply_fade,
    "dither": apply_dither,
    "reference_master": apply_reference_master,
}


def is_mastering_op(op: str) -> bool:
    return op in _DISPATCH


def apply_mastering_step(audio: F32, sr: int, op: str, params: Mapping[str, object]) -> F32:
    fn = _DISPATCH.get(op)
    if fn is None:
        raise MasteringError("DSP_UNSUPPORTED", f"Not a mastering operation: {op!r}")
    return fn(audio, sr, params)
