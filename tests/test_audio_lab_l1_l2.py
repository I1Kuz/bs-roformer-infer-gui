from __future__ import annotations

import builtins
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.audio_lab.analyzer import analyze_audio_file, measure_loudness_bs1770, measure_true_peak_dbtp
from app.audio_lab.contracts import AnalysisCache, AudioAnalysisReport, DspStepSpec
from app.audio_lab.dsp import (
    DspProcessingError,
    apply_highpass,
    apply_loudness_normalize,
    apply_noise_gate,
    apply_trim_silence,
    run_dsp_pipeline,
)
from app.audio_lab.runner import AudioLabSubprocessError, run_analyze_subprocess, run_dsp_subprocess
from app.core.validation import ContractValidationError
from app.inference.protocol import AudioExportFormat


def _write_stereo_wav(path: Path, data: np.ndarray, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data.astype(np.float32), sr, subtype="FLOAT")
    return path


def test_bs1770_sine_loudness_and_normalize_respects_ceiling(tmp_path: Path) -> None:
    sr = 48000
    t = np.arange(sr * 3, dtype=np.float64) / float(sr)
    # 1 kHz stereo sine at 0.25 amplitude -> ~ -12.7 LUFS before normalization.
    sine = np.sin(2.0 * np.pi * 1000.0 * t) * 0.25
    stereo = np.stack([sine, sine], axis=1).astype(np.float32)

    lufs, st_max, _lra = measure_loudness_bs1770(stereo, sr)
    assert math.isfinite(lufs) and -14.0 < lufs < -11.5
    assert st_max >= lufs - 0.5

    norm_14 = apply_loudness_normalize(stereo, sr, target_lufs=-14.0, true_peak_ceiling_dbtp=-1.0)
    lufs_after, _, _ = measure_loudness_bs1770(norm_14, sr)
    assert abs(lufs_after - (-14.0)) < 0.25

    norm_23 = apply_loudness_normalize(stereo, sr, target_lufs=-23.0, true_peak_ceiling_dbtp=-1.0)
    lufs_23, _, _ = measure_loudness_bs1770(norm_23, sr)
    assert abs(lufs_23 - (-23.0)) < 0.25

    # Sparse high crest-factor signal: huge boost to -6 LUFS must stop at -1.0 dBTP ceiling without clipping.
    spiky = stereo * 0.08
    spiky[sr : sr + 8, :] = 0.65
    capped = apply_loudness_normalize(spiky, sr, target_lufs=-6.0, true_peak_ceiling_dbtp=-1.0)
    tp = measure_true_peak_dbtp(capped, sr)
    assert tp <= -0.95


def test_analyzer_bpm_key_silence_clipping_and_cache(tmp_path: Path) -> None:
    sr = 22050
    # Part 1: 120 BPM click track (0.5s beat spacing for 8 seconds) with 1.0s lead + 0.75s trail silence.
    click_dur = 8.0
    n_clicks = int(sr * click_dur)
    t_beat = np.arange(n_clicks, dtype=np.float64) / float(sr)
    clicks = np.zeros((n_clicks,), dtype=np.float64)
    beat_len = int(0.025 * sr)
    env = np.exp(-np.linspace(0.0, 6.0, beat_len))
    pulse = np.sin(2.0 * np.pi * 1000.0 * (np.arange(beat_len) / float(sr))) * env * 0.8
    for beat_idx in range(16):
        pos = round(beat_idx * 0.5 * sr)
        if pos + beat_len < n_clicks:
            clicks[pos : pos + beat_len] += pulse
    # Layer sustained A minor harmonic pad (A2 + A3 + C4 + E4) so musical key resolves to A minor (8A).
    a_minor = (
        0.16 * np.sin(2.0 * np.pi * 110.0 * t_beat)
        + 0.16 * np.sin(2.0 * np.pi * 220.0 * t_beat)
        + 0.14 * np.sin(2.0 * np.pi * 261.63 * t_beat)
        + 0.14 * np.sin(2.0 * np.pi * 329.63 * t_beat)
    )
    active = np.clip(clicks * 0.7 + a_minor, -1.0, 1.0)
    lead = np.zeros((int(1.0 * sr),), dtype=np.float64)
    trail = np.zeros((int(0.75 * sr),), dtype=np.float64)
    mono = np.concatenate([lead, active, trail])
    stereo = np.stack([mono, mono], axis=1).astype(np.float32)

    wav_path = _write_stereo_wav(tmp_path / "am_120bpm.wav", stereo, sr=sr)
    cache_dir = tmp_path / "cache"
    cache = AnalysisCache(cache_dir=cache_dir, max_entries=5)

    report = analyze_audio_file(wav_path, cache=cache)
    assert report.leading_silence_sec == pytest.approx(1.0, abs=0.08)
    assert report.trailing_silence_sec == pytest.approx(0.75, abs=0.08)
    assert len(report.silence_spans) >= 2
    assert abs(report.bpm - 120.0) <= 3.5
    assert report.musical_key == "A minor"
    assert report.camelot_key == "8A"
    assert report.key_confidence > 0.2
    assert report.true_peak_dbtp >= report.sample_peak_dbfs - 0.1

    # Cache hit check + round-trip JSON serialization.
    cached = cache.get(wav_path)
    assert cached is not None
    assert AudioAnalysisReport.from_dict(json.loads(json.dumps(cached.to_dict()))) == report

    # Modify file -> cache miss.
    _write_stereo_wav(wav_path, stereo * 0.5, sr=sr)
    assert cache.get(wav_path) is None


def test_dsp_operations_and_all_silent_protection(tmp_path: Path) -> None:
    sr = 48000
    silent = np.zeros((sr, 2), dtype=np.float32)
    with pytest.raises(DspProcessingError) as exc_info:
        apply_trim_silence(silent, sr, threshold_db=-50.0)
    assert exc_info.value.code == "DSP_ALL_SILENT"

    # Build lead silence (0.5s) + 440Hz + 20Hz rumble + DC offset (0.15) + trail silence (0.5s).
    t_mid = np.arange(sr, dtype=np.float64) / float(sr)
    mid_mono = 0.25 * np.sin(2.0 * np.pi * 440.0 * t_mid) + 0.10 * np.sin(2.0 * np.pi * 20.0 * t_mid) + 0.15
    mid = np.stack([mid_mono, mid_mono], axis=1).astype(np.float32)
    full = np.concatenate([np.zeros((sr // 2, 2), dtype=np.float32), mid, np.zeros((sr // 2, 2), dtype=np.float32)])

    trimmed = apply_trim_silence(full, sr, threshold_db=-50.0, pad_ms=20.0, fade_ms=10.0, mode="both")
    assert trimmed.shape[0] < int(full.shape[0] * 0.7)
    assert trimmed.shape[0] >= sr

    hp = apply_highpass(mid, sr, cutoff_hz=80.0, remove_dc=True)
    assert abs(float(np.mean(hp))) < 1e-3

    # Gate check: quiet section (-60 dB) attenuated relative to loud section (-12 dB).
    quiet = (0.001 * np.sin(2.0 * np.pi * 500.0 * t_mid)).astype(np.float32)
    loud = (0.25 * np.sin(2.0 * np.pi * 500.0 * t_mid)).astype(np.float32)
    gated_in = np.stack([np.concatenate([quiet, loud]), np.concatenate([quiet, loud])], axis=1)
    gated = apply_noise_gate(gated_in, sr, threshold_db=-35.0, range_db=-24.0, attack_ms=5.0, release_ms=40.0)
    quiet_rms_before = float(np.sqrt(np.mean(gated_in[: sr // 2] ** 2)))
    quiet_rms_after = float(np.sqrt(np.mean(gated[: sr // 2] ** 2)))
    loud_rms_before = float(np.sqrt(np.mean(gated_in[sr + sr // 4 :] ** 2)))
    loud_rms_after = float(np.sqrt(np.mean(gated[sr + sr // 4 :] ** 2)))
    assert quiet_rms_after < quiet_rms_before * 0.2
    assert abs(loud_rms_after - loud_rms_before) < loud_rms_before * 0.05

    # Refusal to overwrite existing output when silent pipeline fails.
    silent_path = _write_stereo_wav(tmp_path / "silent.wav", silent, sr=sr)
    out_path = tmp_path / "out.wav"
    out_path.write_bytes(b"KEEP_ME")
    with pytest.raises(DspProcessingError):
        run_dsp_pipeline(silent_path, [DspStepSpec("trim_silence", {"threshold_db": -50.0})], out_path)
    assert out_path.read_bytes() == b"KEEP_ME"

    with pytest.raises(ContractValidationError):
        DspStepSpec("highpass", {"cutoff_hz": 5.0})  # < 10 Hz rejected


def test_thin_gui_subprocess_delegation_without_ml_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    sig = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_in = _write_stereo_wav(tmp_path / "input.wav", np.stack([sig, sig], axis=1), sr=sr)
    wav_out = tmp_path / "processed.wav"
    cache_dir = tmp_path / "lab_cache"

    py_exe = Path(sys.executable)
    src_dir = Path(__file__).resolve().parents[1] / "src"

    real_import = builtins.__import__
    blocked = ("numpy", "scipy", "librosa", "soundfile", "soxr")

    def _guard_import(name: str, *args: object, **kwargs: object) -> object:
        root = name.split(".")[0]
        if root in blocked:
            raise ImportError(f"Simulated thin-GUI excluded module: {name}")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", _guard_import)

    report = run_analyze_subprocess(wav_in, cache_dir=cache_dir, python_exe=py_exe, src_dir=src_dir)
    assert report.sample_rate == 48000
    assert report.duration_sec == pytest.approx(2.0, abs=0.05)

    dsp_res = run_dsp_subprocess(
        wav_in,
        [
            DspStepSpec("highpass", {"cutoff_hz": 40.0, "remove_dc": True}),
            DspStepSpec("loudness_normalize", {"target_lufs": -16.0, "true_peak_ceiling_dbtp": -1.0}),
        ],
        wav_out,
        export_format=AudioExportFormat.WAV_24,
        python_exe=py_exe,
        src_dir=src_dir,
    )
    assert dsp_res.output_path == wav_out
    assert wav_out.is_file()
    assert abs(dsp_res.integrated_lufs - (-16.0)) < 0.4
    assert dsp_res.true_peak_dbtp <= -0.9

    with pytest.raises(AudioLabSubprocessError):
        run_analyze_subprocess(tmp_path / "missing.wav", cache_dir=cache_dir, python_exe=py_exe, src_dir=src_dir)
