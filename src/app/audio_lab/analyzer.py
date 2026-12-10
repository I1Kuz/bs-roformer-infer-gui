"""Audio analysis engine (ITU-R BS.1770-4 LUFS, 4x True Peak, BPM, Key/Camelot, Silence).

Runs inside the external Python runtime so heavy numerical dependencies (`numpy`,
`scipy`, `librosa`, `soxr`, `soundfile`) never load into the thin GUI process.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import librosa
import numpy as np
import scipy.signal
import soundfile as sf
import soxr
from numpy.typing import NDArray

from app.audio_engine.mixer import decode_audio_file, resample_stereo
from app.audio_lab.contracts import (
    ANALYSIS_VERSION,
    SPECTRUM_BANDS,
    AnalysisCache,
    AudioAnalysisReport,
    compute_fast_sha256,
)
from app.inference.contracts import InputFingerprint

_BS1770_SR = 48000
_SILENCE_FRAME_SEC = 0.010
_SILENCE_THRESHOLD_DB = -50.0
_MIN_INTERNAL_SILENCE_SEC = 0.35

# ITU-R BS.1770-4 exact biquad filter coefficients specified at 48 kHz.
_K_PRE_B = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
_K_PRE_A = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
_K_RLB_B = np.array([1.0, -2.0, 1.0], dtype=np.float64)
_K_RLB_A = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)

# Krumhansl-Schmuckler key-finding profiles (C-rooted).
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)

_PITCH_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_CAMELOT_MAJOR = {
    "C": "8B",
    "C#": "3B",
    "D": "10B",
    "Eb": "5B",
    "E": "12B",
    "F": "7B",
    "F#": "2B",
    "G": "9B",
    "Ab": "4B",
    "A": "11B",
    "Bb": "6B",
    "B": "1B",
}
_CAMELOT_MINOR = {
    "C": "5A",
    "C#": "12A",
    "D": "7A",
    "Eb": "2A",
    "E": "9A",
    "F": "4A",
    "F#": "11A",
    "G": "6A",
    "Ab": "1A",
    "A": "8A",
    "Bb": "3A",
    "B": "10A",
}


def _lin_to_db(val: float, floor: float = -120.0) -> float:
    if not math.isfinite(val) or val <= 0.0:
        return floor
    return max(floor, 20.0 * math.log10(val))


def _apply_k_weighting_48k(audio_48k: NDArray[np.float32]) -> NDArray[np.float64]:
    x = np.asarray(audio_48k, dtype=np.float64)
    lfilter_fn = cast(object, scipy.signal.lfilter)
    y1 = cast(NDArray[np.float64], lfilter_fn(_K_PRE_B, _K_PRE_A, x, axis=0))  # type: ignore[operator]
    y2 = cast(NDArray[np.float64], lfilter_fn(_K_RLB_B, _K_RLB_A, y1, axis=0))  # type: ignore[operator]
    return np.asarray(y2, dtype=np.float64)


def _block_energies(k_weighted: NDArray[np.float64], win_samples: int, hop_samples: int) -> NDArray[np.float64]:
    n = int(k_weighted.shape[0])
    if n <= 0:
        return np.zeros((0,), dtype=np.float64)
    sq = k_weighted * k_weighted
    # Stereo channel weights are G_L = G_R = 1.0 per BS.1770-4; sum over channels.
    ch_sum = np.sum(sq, axis=1)
    if n < win_samples:
        return np.array([float(np.mean(ch_sum))], dtype=np.float64)
    cumsum = np.concatenate([np.zeros((1,), dtype=np.float64), np.cumsum(ch_sum, dtype=np.float64)])
    starts = np.arange(0, n - win_samples + 1, hop_samples, dtype=np.int64)
    means = (cumsum[starts + win_samples] - cumsum[starts]) / float(win_samples)
    return np.asarray(means, dtype=np.float64)


def measure_loudness_bs1770(audio: NDArray[np.float32], sample_rate: int) -> tuple[float, float, float]:
    """Returns (integrated_lufs, short_term_max_lufs, lra_lu) per ITU-R BS.1770-4 & EBU R128."""
    audio_48k = resample_stereo(audio, sample_rate, _BS1770_SR) if sample_rate != _BS1770_SR else audio
    kw = _apply_k_weighting_48k(audio_48k)

    z_400 = _block_energies(kw, int(0.4 * _BS1770_SR), int(0.1 * _BS1770_SR))
    if z_400.size == 0:
        return -120.0, -120.0, 0.0

    l_400 = -0.691 + 10.0 * np.log10(np.maximum(z_400, 1e-12))
    abs_mask = l_400 > -70.0
    if not np.any(abs_mask):
        integrated = -120.0
    else:
        rel_thresh = -0.691 + 10.0 * math.log10(max(float(np.mean(z_400[abs_mask])), 1e-12)) - 10.0
        rel_mask = l_400 > rel_thresh
        selected = z_400[rel_mask] if np.any(rel_mask) else z_400[abs_mask]
        integrated = max(-120.0, -0.691 + 10.0 * math.log10(max(float(np.mean(selected)), 1e-12)))

    z_3s = _block_energies(kw, 3 * _BS1770_SR, int(0.1 * _BS1770_SR))
    l_3s = -0.691 + 10.0 * np.log10(np.maximum(z_3s, 1e-12))
    short_term_max = max(-120.0, float(np.max(l_3s))) if l_3s.size > 0 else integrated

    st_abs_mask = l_3s > -70.0
    if np.count_nonzero(st_abs_mask) < 2:
        lra = 0.0
    else:
        st_rel = -0.691 + 10.0 * math.log10(max(float(np.mean(z_3s[st_abs_mask])), 1e-12)) - 20.0
        st_gated = l_3s[l_3s > st_rel]
        if st_gated.size < 2:
            lra = 0.0
        else:
            p10, p95 = np.percentile(st_gated, [10.0, 95.0])
            lra = max(0.0, float(p95 - p10))

    return float(integrated), float(short_term_max), float(lra)


def measure_true_peak_dbtp(audio: NDArray[np.float32], sample_rate: int, *, oversample: int = 4) -> float:
    """Computes 4x oversampled True Peak level in dBTP in bounded-memory chunks."""
    n = int(audio.shape[0])
    if n <= 0:
        return -120.0
    chunk_frames = max(4096, sample_rate * 8)
    pad = 128
    max_abs = 0.0
    for start in range(0, n, chunk_frames):
        stop = min(n, start + chunk_frames)
        ctx_start = max(0, start - pad)
        ctx_stop = min(n, stop + pad)
        seg = np.asarray(audio[ctx_start:ctx_stop], dtype=np.float32)
        up = np.asarray(soxr.resample(seg, float(sample_rate), float(sample_rate * oversample), quality="VHQ"))
        if up.size > 0:
            max_abs = max(max_abs, float(np.max(np.abs(up))))
    return _lin_to_db(max_abs)


def _estimate_bpm_and_key(audio: NDArray[np.float32], sample_rate: int) -> tuple[float, float, str, str, float]:
    """Returns (bpm, bpm_confidence, musical_key, camelot_key, key_confidence)."""
    if audio.shape[0] <= 0 or float(np.max(np.abs(audio))) < 1e-5:
        return 0.0, 0.0, "Unknown", "--", 0.0

    analysis_sr = 22050
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if sample_rate != analysis_sr:
        mono = np.asarray(soxr.resample(mono, float(sample_rate), float(analysis_sr), quality="HQ"), dtype=np.float32)

    duration = float(mono.shape[0]) / float(analysis_sr)
    if duration < 0.5:
        return 0.0, 0.0, "Unknown", "--", 0.0

    # Trim to at most 4 minutes centered for speed while staying representative on long tracks.
    max_samples = analysis_sr * 240
    if mono.shape[0] > max_samples:
        mid = mono.shape[0] // 2
        half = max_samples // 2
        mono = mono[mid - half : mid + half]

    onset_fn = cast(object, librosa.onset.onset_strength)
    onset_env = cast(NDArray[np.float32], onset_fn(y=mono, sr=analysis_sr))  # type: ignore[operator]
    bpm = 0.0
    bpm_conf = 0.0
    if float(np.max(onset_env)) > 1e-6:
        tempo_arr, _beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=analysis_sr, start_bpm=120.0)
        raw_bpm = float(np.atleast_1d(tempo_arr)[0]) if np.size(tempo_arr) > 0 else 0.0
        if math.isfinite(raw_bpm) and raw_bpm > 0.0:
            bpm = raw_bpm
            while bpm < 60.0:
                bpm *= 2.0
            while bpm > 180.0:
                bpm /= 2.0
            tgram = librosa.feature.tempogram(onset_envelope=onset_env, sr=analysis_sr)
            profile = np.mean(tgram, axis=1)
            med = float(np.median(profile))
            peak = float(np.max(profile))
            if peak > 0.0:
                bpm_conf = min(1.0, max(0.0, (peak - med) / (peak + 1e-9)))

    try:
        chroma = librosa.feature.chroma_cqt(y=mono, sr=analysis_sr)
    except Exception:
        chroma = librosa.feature.chroma_stft(y=mono, sr=analysis_sr)

    chroma_vec = np.mean(chroma, axis=1).astype(np.float64)
    if float(np.linalg.norm(chroma_vec)) <= 1e-9:
        return round(bpm, 2), round(bpm_conf, 3), "Unknown", "--", 0.0

    c_norm = (chroma_vec - np.mean(chroma_vec)) / (np.std(chroma_vec) + 1e-12)
    candidates: list[tuple[float, str, str]] = []
    for root_idx, pitch in enumerate(_PITCH_NAMES):
        for mode_name, profile, camelot_map in (
            ("major", _KS_MAJOR, _CAMELOT_MAJOR),
            ("minor", _KS_MINOR, _CAMELOT_MINOR),
        ):
            rotated = np.roll(profile, root_idx)
            p_norm = (rotated - np.mean(rotated)) / (np.std(rotated) + 1e-12)
            corr = float(np.dot(c_norm, p_norm) / 12.0)
            candidates.append((corr, f"{pitch} {mode_name}", camelot_map[pitch]))

    candidates.sort(key=lambda item: item[0], reverse=True)
    best_corr, best_key, best_camelot = candidates[0]
    second_corr = candidates[1][0] if len(candidates) > 1 else 0.0
    margin = max(0.0, best_corr - second_corr)
    key_conf = min(1.0, max(0.0, 0.55 * max(0.0, best_corr) + 2.5 * margin))
    return round(bpm, 2), round(bpm_conf, 3), best_key, best_camelot, round(key_conf, 3)


def _detect_silence(
    audio: NDArray[np.float32],
    sample_rate: int,
    *,
    threshold_db: float = _SILENCE_THRESHOLD_DB,
    min_span_sec: float = _MIN_INTERNAL_SILENCE_SEC,
) -> tuple[float, float, tuple[tuple[float, float], ...]]:
    """Returns (leading_silence_sec, trailing_silence_sec, silence_spans)."""
    n = int(audio.shape[0])
    duration = float(n) / float(sample_rate)
    if n <= 0:
        return 0.0, 0.0, ()

    frame_len = max(1, round(_SILENCE_FRAME_SEC * sample_rate))
    n_frames = max(1, (n + frame_len - 1) // frame_len)
    mono_sq = np.mean(np.square(audio, dtype=np.float64), axis=1)
    thresh_lin_sq = (10.0 ** (threshold_db / 20.0)) ** 2

    active = np.zeros((n_frames,), dtype=bool)
    for idx in range(n_frames):
        s = idx * frame_len
        e = min(n, s + frame_len)
        active[idx] = float(np.mean(mono_sq[s:e])) >= thresh_lin_sq

    active_indices = np.flatnonzero(active)
    if active_indices.size == 0:
        return round(duration, 3), 0.0, ((0.0, round(duration, 3)),) if duration >= min_span_sec else ()

    first_active = int(active_indices[0])
    last_active = int(active_indices[-1])
    leading = min(duration, float(first_active * frame_len) / float(sample_rate))
    trailing_start = min(duration, float(min(n, (last_active + 1) * frame_len)) / float(sample_rate))
    trailing = max(0.0, duration - trailing_start)

    spans: list[tuple[float, float]] = []
    run_start: int | None = None
    for idx, is_act in enumerate(active):
        if not is_act and run_start is None:
            run_start = idx
        elif is_act and run_start is not None:
            s_t = float(run_start * frame_len) / float(sample_rate)
            e_t = float(idx * frame_len) / float(sample_rate)
            if (e_t - s_t) >= min_span_sec:
                spans.append((round(s_t, 3), round(e_t, 3)))
            run_start = None
    if run_start is not None:
        s_t = float(run_start * frame_len) / float(sample_rate)
        if (duration - s_t) >= min_span_sec:
            spans.append((round(s_t, 3), round(duration, 3)))

    return round(leading, 3), round(trailing, 3), tuple(spans)


def measure_stereo_image(audio: NDArray[np.float32]) -> tuple[float, float]:
    """Returns (L/R correlation in [-1, 1], side/mid RMS ratio). Silent or mono-identical audio -> (1.0, 0.0)."""
    x = np.asarray(audio, dtype=np.float64)
    left = x[:, 0]
    right = x[:, 1]
    ll = float(np.dot(left, left))
    rr = float(np.dot(right, right))
    if ll <= 1e-12 or rr <= 1e-12:
        corr = 1.0 if ll <= 1e-12 and rr <= 1e-12 else 0.0
    else:
        corr = float(np.dot(left, right)) / math.sqrt(ll * rr)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    mm = float(np.dot(mid, mid))
    ss = float(np.dot(side, side))
    width = 0.0 if mm <= 1e-12 and ss <= 1e-12 else (math.sqrt(ss / mm) if mm > 1e-12 else 10.0)
    return max(-1.0, min(1.0, corr)), min(10.0, width)


def average_spectrum(audio: NDArray[np.float32], sample_rate: int, *, nperseg: int = 8192) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Welch power spectrum of the mid channel (bounded to ~4 minutes taken from the middle)."""
    mono = np.mean(np.asarray(audio, dtype=np.float64), axis=1)
    max_len = sample_rate * 240
    if mono.shape[0] > max_len:
        start = (mono.shape[0] - max_len) // 2
        mono = mono[start : start + max_len]
    seg = int(min(nperseg, max(256, mono.shape[0])))
    welch_fn = cast(object, scipy.signal.welch)
    freqs, psd = cast(
        tuple[NDArray[np.float64], NDArray[np.float64]],
        welch_fn(mono, fs=float(sample_rate), nperseg=seg, window="hann", scaling="spectrum"),  # type: ignore[operator]
    )
    return np.asarray(freqs, dtype=np.float64), np.asarray(psd, dtype=np.float64)


def measure_spectrum(audio: NDArray[np.float32], sample_rate: int) -> tuple[tuple[float, ...], float]:
    """Returns (six band levels in dB relative to total power, high-frequency roll-off in Hz)."""
    if audio.shape[0] < 256 or float(np.max(np.abs(audio))) < 1e-6:
        return tuple(-120.0 for _ in SPECTRUM_BANDS), 0.0
    freqs, psd = average_spectrum(audio, sample_rate)
    total = float(np.sum(psd[freqs >= 20.0])) + 1e-20
    bands: list[float] = []
    for _name, lo, hi in SPECTRUM_BANDS:
        mask = (freqs >= lo) & (freqs < min(hi, 0.5 * sample_rate))
        power = float(np.sum(psd[mask])) if np.any(mask) else 0.0
        bands.append(round(max(-120.0, 10.0 * math.log10(power / total + 1e-20)), 2))

    # Roll-off: highest frequency whose smoothed level stays within 50 dB of the 1-4 kHz reference.
    # Lossy encoders (MP3/AAC) leave a brick-wall cut at ~16 kHz that this detects.
    psd_db = 10.0 * np.log10(psd + 1e-20)
    smooth = np.convolve(np.pad(psd_db, 4, mode="edge"), np.ones((9,), dtype=np.float64) / 9.0, mode="valid")
    ref_mask = (freqs >= 1000.0) & (freqs <= 4000.0)
    if not np.any(ref_mask):
        return tuple(bands), 0.0
    ref_level = float(np.mean(smooth[ref_mask]))
    above = np.flatnonzero((smooth > ref_level - 50.0) & (freqs >= 1000.0))
    rolloff = float(freqs[int(above[-1])]) if above.size else 0.0
    return tuple(bands), round(min(rolloff, 0.5 * sample_rate), 1)


def _probe_channel_count(path: Path, fallback: int) -> int:
    try:
        return max(1, int(sf.info(str(path)).channels))
    except Exception:
        return fallback


def analyze_audio_file(
    file_path: Path,
    *,
    cache: AnalysisCache | None = None,
    force: bool = False,
) -> AudioAnalysisReport:
    """Computes (or retrieves from disk cache) an AudioAnalysisReport for ``file_path``."""
    resolved = file_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Audio file not found: {resolved}")

    if cache is not None and not force:
        cached = cache.get(resolved)
        if cached is not None:
            return cached

    fingerprint = InputFingerprint(size_bytes=int(resolved.stat().st_size), sha256=compute_fast_sha256(resolved))
    audio, sr = decode_audio_file(resolved)
    channels = _probe_channel_count(resolved, fallback=int(audio.shape[1]))
    duration = float(audio.shape[0]) / float(sr)

    rms_lin = float(math.sqrt(max(0.0, float(np.mean(np.square(audio, dtype=np.float64))))))
    sample_peak_lin = float(np.max(np.abs(audio)))
    clipped = int(np.sum(np.any(np.abs(audio) >= 0.9999, axis=1)))
    dc_offset = float(np.mean(audio, dtype=np.float64))

    integrated_lufs, short_term_max, lra_lu = measure_loudness_bs1770(audio, sr)
    true_peak_dbtp = measure_true_peak_dbtp(audio, sr)
    bpm, bpm_conf, musical_key, camelot_key, key_conf = _estimate_bpm_and_key(audio, sr)
    leading_silence, trailing_silence, silence_spans = _detect_silence(audio, sr)
    correlation, width_ratio = measure_stereo_image(audio)
    band_levels, rolloff_hz = measure_spectrum(audio, sr)
    rms_db = _lin_to_db(rms_lin)
    peak_db = _lin_to_db(sample_peak_lin)
    crest_db = max(0.0, peak_db - rms_db) if sample_peak_lin > 0.0 else 0.0
    plr = max(0.0, true_peak_dbtp - integrated_lufs) if integrated_lufs > -70.0 else 0.0

    report = AudioAnalysisReport(
        analysis_version=ANALYSIS_VERSION,
        file_path=str(resolved),
        input_fingerprint=fingerprint,
        duration_sec=round(duration, 3),
        sample_rate=int(sr),
        channels=channels,
        integrated_lufs=round(integrated_lufs, 2),
        short_term_max_lufs=round(short_term_max, 2),
        lra_lu=round(lra_lu, 2),
        rms_dbfs=round(_lin_to_db(rms_lin), 2),
        sample_peak_dbfs=round(_lin_to_db(sample_peak_lin), 2),
        true_peak_dbtp=round(true_peak_dbtp, 2),
        clipped_samples=clipped,
        dc_offset=round(dc_offset, 6),
        bpm=bpm,
        bpm_confidence=bpm_conf,
        musical_key=musical_key,
        camelot_key=camelot_key,
        key_confidence=key_conf,
        leading_silence_sec=leading_silence,
        trailing_silence_sec=trailing_silence,
        silence_spans=silence_spans,
        crest_factor_db=round(crest_db, 2),
        plr_lu=round(plr, 2),
        stereo_correlation=round(correlation, 3),
        stereo_width_ratio=round(width_ratio, 3),
        band_levels_db=band_levels,
        high_freq_rolloff_hz=rolloff_hz,
    )
    if cache is not None:
        cache.put(report)
    return report
