"""MS0/MS1: mastering metrics, contracts and DSP processors (run with the dev venv's numpy/scipy/soxr)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.audio_lab.analyzer import (
    analyze_audio_file,
    measure_loudness_bs1770,
    measure_spectrum,
    measure_stereo_image,
    measure_true_peak_dbtp,
)
from app.audio_lab.contracts import (
    DSP_OPERATIONS,
    SPECTRUM_BANDS,
    AudioAnalysisReport,
    DspStepSpec,
    analysis_warning_codes,
)
from app.audio_lab.dsp import apply_dsp_step, run_dsp_pipeline
from app.audio_lab.dsp_schema import DELIVERY_PROFILES, dsp_schema_for_ui, lossy_headroom_warning
from app.core.validation import ContractValidationError

SR = 44100


def _sine(freq: float, amp: float, seconds: float = 2.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    return amp * np.sin(2.0 * np.pi * freq * t)


def _stereo(mono: np.ndarray) -> np.ndarray:
    return np.stack([mono, mono], axis=1).astype(np.float32)


def _rms_db(x: np.ndarray) -> float:
    return 20.0 * math.log10(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-12)


def _step(op: str, **params: object) -> DspStepSpec:
    return DspStepSpec.from_dict({"operation": op, "params": params})


def _music_like(seconds: float = 6.0, seed: int = 1) -> np.ndarray:
    """Pink-ish noise with transient bursts and a little stereo spread."""
    rng = np.random.default_rng(seed)
    n = int(SR * seconds)
    white = rng.standard_normal((n, 2))
    spec = np.fft.rfft(white, axis=0)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    spec /= np.sqrt(np.maximum(f, 20.0))[:, None]
    pink = np.fft.irfft(spec, n=n, axis=0)
    pink /= np.max(np.abs(pink))
    mid = pink[:, 0] * 0.3
    side = pink[:, 1] * 0.06
    env = 1.0 + 2.5 * (np.sin(2 * np.pi * 2.0 * np.arange(n) / SR) > 0.97)
    return np.stack([(mid + side) * env, (mid - side) * env], axis=1).astype(np.float32)


# ------------------------------------------------------------------ MS0 contracts / schema


def test_all_operations_have_schema_and_defaults_validate() -> None:
    schema = dsp_schema_for_ui("en")
    ops = schema["operations"]
    assert isinstance(ops, dict)
    for op in DSP_OPERATIONS:
        assert op in ops
        if op in ("reference_master", "matchering_master", "vst3_fx"):
            continue  # need a path
        spec = DspStepSpec.from_dict({"operation": op, "params": {}})
        assert spec.to_dict()["operation"] == op
    uk = dsp_schema_for_ui("uk")["operations"]
    assert isinstance(uk, dict)
    assert uk["true_peak_limiter"]["label"] != ops["true_peak_limiter"]["label"]  # type: ignore[index]


@pytest.mark.parametrize(
    ("op", "params"),
    [
        ("compressor", {"ratio": 50.0}),
        ("compressor", {"threshold_db": 3.0}),
        ("true_peak_limiter", {"ceiling_dbtp": 0.5}),
        ("true_peak_limiter", {"target_lufs": -2.0}),
        ("stereo_imager", {"mono_bass_hz": 20.0}),
        ("saturator", {"oversample": 3}),
        ("saturator", {"mode": "fuzz"}),
        ("fade", {"curve": "log"}),
        ("master_eq", {"unknown": 1.0}),
        ("master_eq", {"ms_mode": 1}),
        ("multiband_compressor", {"low_xover_hz": 300.0, "high_xover_hz": 400.0}),
        ("vst3_fx", {"plugin_path": "x.vst3", "parameters_json": "[1, 2]"}),
        ("reference_master", {"reference_path": "  "}),
        ("compressor", {"ratio": float("nan")}),
    ],
)
def test_invalid_mastering_params_rejected(op: str, params: dict[str, object]) -> None:
    with pytest.raises(ContractValidationError):
        _ = DspStepSpec.from_dict({"operation": op, "params": params})


def test_optional_target_and_zero_disable() -> None:
    lim = _step("true_peak_limiter", target_lufs=None)
    assert "target_lufs" not in lim.params
    assert _step("true_peak_limiter", target_lufs=-9.5).params["target_lufs"] == -9.5
    assert _step("stereo_imager", mono_bass_hz=0).params["mono_bass_hz"] == 0.0


def test_reference_digest_tracks_reference_file(tmp_path: Path) -> None:
    ref = tmp_path / "ref.wav"
    _ = ref.write_bytes(b"one")
    spec = _step("reference_master", reference_path=str(ref))
    d1 = spec.dsp_digest()
    _ = ref.write_bytes(b"two")
    assert spec.dsp_digest() != d1
    # Classic steps keep their historic digest (no "files" member).
    assert _step("trim_silence").dsp_digest() == _step("trim_silence").dsp_digest()


def test_delivery_profiles_and_lossy_warning() -> None:
    ids = {p.id: p for p in DELIVERY_PROFILES}
    assert ids["streaming"].target_lufs == -14.0 and ids["club"].ceiling_dbtp == -1.5
    assert lossy_headroom_warning("MP3_320", -0.5)
    assert not lossy_headroom_warning("MP3_320", -1.0)
    assert not lossy_headroom_warning("WAV_24", -0.1)


def test_report_v2_roundtrip_and_old_version_rejected() -> None:
    from app.inference.contracts import InputFingerprint

    rep = AudioAnalysisReport(
        analysis_version=2,
        file_path="x.wav",
        input_fingerprint=InputFingerprint(size_bytes=1, sha256="b" * 64),
        duration_sec=1.0,
        sample_rate=44100,
        channels=2,
        integrated_lufs=-8.0,
        short_term_max_lufs=-7.0,
        lra_lu=2.0,
        rms_dbfs=-9.0,
        sample_peak_dbfs=-4.0,
        true_peak_dbtp=-3.9,
        clipped_samples=0,
        dc_offset=0.0,
        bpm=120.0,
        bpm_confidence=0.5,
        musical_key="A minor",
        camelot_key="8A",
        key_confidence=0.5,
        leading_silence_sec=0.0,
        trailing_silence_sec=0.0,
        crest_factor_db=5.0,
        plr_lu=4.1,
        stereo_correlation=-0.2,
        stereo_width_ratio=1.1,
        band_levels_db=(-2.0, -5.0, -8.0, -10.0, -20.0, -35.0),
        high_freq_rolloff_hz=15000.0,
    )
    back = AudioAnalysisReport.from_dict(rep.to_dict())
    assert back == rep
    codes = analysis_warning_codes(rep)
    assert {"over_compressed", "phase_issue", "lossy_rolloff", "sub_rumble"} <= set(codes)
    old = rep.to_dict()
    old["analysis_version"] = 1
    with pytest.raises(ContractValidationError):
        _ = AudioAnalysisReport.from_dict(old)


# ------------------------------------------------------------------ MS0 analyzer metrics


def test_stereo_image_metrics() -> None:
    s = _sine(440.0, 0.5)
    assert measure_stereo_image(_stereo(s)) == pytest.approx((1.0, 0.0), abs=1e-6)
    inv = np.stack([s, -s], axis=1).astype(np.float32)
    corr, width = measure_stereo_image(inv)
    assert corr == pytest.approx(-1.0, abs=1e-6) and width == 10.0
    rng = np.random.default_rng(0)
    uncorr = rng.standard_normal((SR, 2)).astype(np.float32) * 0.1
    corr2, width2 = measure_stereo_image(uncorr)
    assert abs(corr2) < 0.05 and 0.9 < width2 < 1.1


def test_spectrum_bands_and_rolloff_detects_lowpass() -> None:
    rng = np.random.default_rng(3)
    noise = rng.standard_normal((SR * 4, 2)) * 0.1
    bands, rolloff = measure_spectrum(noise.astype(np.float32), SR)
    assert len(bands) == len(SPECTRUM_BANDS)
    assert rolloff > 19000.0
    # MP3-style brick wall at 16 kHz.
    import scipy.signal

    sos = scipy.signal.ellip(12, 0.1, 90.0, 16000.0, fs=SR, output="sos")
    lp = scipy.signal.sosfilt(sos, noise, axis=0).astype(np.float32)
    _b2, rolloff_lp = measure_spectrum(lp, SR)
    assert 15000.0 < rolloff_lp < 17500.0
    # Low sine concentrates energy in the "low" band.
    b3, _r3 = measure_spectrum(_stereo(_sine(100.0, 0.5)), SR)
    assert max(range(6), key=lambda i: b3[i]) == 1


def test_analyze_file_contains_v2_metrics(tmp_path: Path) -> None:
    path = tmp_path / "m.wav"
    sf.write(str(path), _music_like(4.0), SR, subtype="FLOAT")
    rep = analyze_audio_file(path)
    d = rep.to_dict()
    assert d["analysis_version"] == 2
    assert rep.crest_factor_db > 3.0
    assert rep.plr_lu > 0.0
    assert 0.5 < rep.stereo_correlation <= 1.0
    assert len(rep.band_levels_db) == 6 and rep.high_freq_rolloff_hz > 10000.0
    assert d["spectrum_bands"] == [b[0] for b in SPECTRUM_BANDS]


# ------------------------------------------------------------------ MS1 processors


def test_master_eq_identity_and_low_shelf_boost() -> None:
    x = _stereo(_sine(60.0, 0.2) + _sine(5000.0, 0.2))
    flat = apply_dsp_step(x, SR, _step("master_eq"))
    np.testing.assert_allclose(flat, x, atol=1e-6)
    boosted = apply_dsp_step(_stereo(_sine(50.0, 0.1)), SR, _step("master_eq", low_shelf_db=6.0))
    gain = _rms_db(boosted[SR:]) - _rms_db(_sine(50.0, 0.1)[SR:])
    assert 5.0 < gain < 6.5
    high = apply_dsp_step(_stereo(_sine(50.0, 0.1)), SR, _step("master_eq", high_shelf_db=6.0))
    assert abs(_rms_db(high[SR:]) - _rms_db(_sine(50.0, 0.1)[SR:])) < 0.3


def test_master_eq_side_low_cut_monoizes_bass() -> None:
    s = _sine(60.0, 0.3)
    wide = np.stack([s, -s * 0.5], axis=1).astype(np.float32)
    out = apply_dsp_step(wide, SR, _step("master_eq", side_low_cut_hz=150.0))
    side = 0.5 * (out[SR:, 0] - out[SR:, 1])
    assert _rms_db(side) < _rms_db(0.5 * (wide[SR:, 0] - wide[SR:, 1])) - 15.0


def test_compressor_static_gain_reduction() -> None:
    # Peak -6 dBFS, threshold -18, ratio 4, hard knee -> 12 dB over -> 9 dB of reduction.
    x = _stereo(_sine(1000.0, 10 ** (-6 / 20)))
    out = apply_dsp_step(x, SR, _step("compressor", threshold_db=-18.0, ratio=4.0, knee_db=0.0, attack_ms=1.0, release_ms=50.0))
    reduction = _rms_db(x[SR:]) - _rms_db(out[SR:])
    assert 8.0 < reduction < 10.0
    quiet = _stereo(_sine(1000.0, 0.01))
    np.testing.assert_allclose(apply_dsp_step(quiet, SR, _step("compressor")), quiet, atol=1e-6)
    half = apply_dsp_step(x, SR, _step("compressor", threshold_db=-18.0, ratio=4.0, knee_db=0.0, mix=0.0))
    np.testing.assert_allclose(half, x, atol=1e-6)


def test_multiband_neutral_is_allpass_and_compresses_low_band() -> None:
    x = _music_like(4.0)
    neutral = apply_dsp_step(x, SR, _step("multiband_compressor", low_ratio=1.0, mid_ratio=1.0, high_ratio=1.0))
    assert abs(_rms_db(neutral) - _rms_db(x)) < 0.2
    loud_bass = _stereo(_sine(60.0, 0.7) + _sine(6000.0, 0.05))
    out = apply_dsp_step(loud_bass, SR, _step("multiband_compressor", low_threshold_db=-24.0, low_ratio=6.0, high_ratio=1.0, mid_ratio=1.0))
    assert _rms_db(out[SR:]) < _rms_db(loud_bass[SR:]) - 6.0


def test_deesser_targets_sibilance_only() -> None:
    hiss = _stereo(_sine(7000.0, 0.5))
    body = _stereo(_sine(200.0, 0.5))
    p = {"center_hz": 7000.0, "threshold_db": -30.0, "max_reduction_db": -12.0}
    assert _rms_db(apply_dsp_step(hiss, SR, _step("deesser", **p))[SR:]) < _rms_db(hiss[SR:]) - 6.0
    assert abs(_rms_db(apply_dsp_step(body, SR, _step("deesser", **p))[SR:]) - _rms_db(body[SR:])) < 0.5
    listen = apply_dsp_step(body, SR, _step("deesser", listen_sibilance=True, **p))
    assert _rms_db(listen[SR:]) < _rms_db(body[SR:]) - 30.0


@pytest.mark.parametrize("mode", ["soft_clip", "tape_tanh"])
def test_saturator_reduces_crest_factor(mode: str) -> None:
    x = _music_like(3.0) * 2.5
    out = apply_dsp_step(x.astype(np.float32), SR, _step("saturator", drive_db=9.0, mode=mode))
    crest_in = 20 * math.log10(float(np.max(np.abs(x)))) - _rms_db(x)
    crest_out = 20 * math.log10(float(np.max(np.abs(out)))) - _rms_db(out)
    assert crest_out < crest_in - 1.0
    assert np.all(np.isfinite(out))


def test_stereo_imager_width_and_mono_bass() -> None:
    x = _music_like(3.0)
    mono = apply_dsp_step(x, SR, _step("stereo_imager", width=0.0))
    np.testing.assert_allclose(mono[:, 0], mono[:, 1], atol=1e-6)
    _c, w1 = measure_stereo_image(x)
    _c2, w2 = measure_stereo_image(apply_dsp_step(x, SR, _step("stereo_imager", width=1.6)))
    assert w2 == pytest.approx(w1 * 1.6, rel=0.02)
    s = _sine(50.0, 0.3)
    wide_bass = np.stack([s, -s], axis=1).astype(np.float32)
    out = apply_dsp_step(wide_bass, SR, _step("stereo_imager", mono_bass_hz=150.0))
    assert _rms_db(out[SR:]) < _rms_db(wide_bass[SR:]) - 15.0


@pytest.mark.parametrize("ceiling", [-1.0, -0.3, -3.0])
def test_true_peak_limiter_invariant(ceiling: float) -> None:
    x = (_music_like(5.0, seed=7) * 4.0).astype(np.float32)  # heavily over 0 dBFS
    out = apply_dsp_step(x, SR, _step("true_peak_limiter", ceiling_dbtp=ceiling))
    assert measure_true_peak_dbtp(out, SR) <= ceiling + 0.05
    assert out.shape == x.shape


def test_true_peak_limiter_reaches_loudness_target() -> None:
    x = _music_like(8.0, seed=11)
    out = apply_dsp_step(x, SR, _step("true_peak_limiter", ceiling_dbtp=-1.0, target_lufs=-11.0))
    lufs, _st, _lra = measure_loudness_bs1770(out, SR)
    assert abs(lufs - (-11.0)) < 1.0
    assert measure_true_peak_dbtp(out, SR) <= -0.95


def test_fade_and_dither() -> None:
    x = _stereo(np.full(SR, 0.5))
    out = apply_dsp_step(x, SR, _step("fade", fade_in_ms=100.0, fade_out_ms=200.0, curve="s_curve"))
    assert abs(float(out[0, 0])) < 1e-6 and abs(float(out[-1, 0])) < 1e-6
    assert float(out[SR // 2, 0]) == pytest.approx(0.5)
    d1 = apply_dsp_step(x, SR, _step("dither", bits=16, seed=5))
    d2 = apply_dsp_step(x, SR, _step("dither", bits=16, seed=5))
    np.testing.assert_array_equal(d1, d2)
    assert 0.0 < float(np.max(np.abs(d1 - x))) <= 2.0 ** -15 + 1e-7


def test_reference_master_moves_tonality_toward_reference(tmp_path: Path) -> None:
    import scipy.signal

    base = _music_like(6.0, seed=21).astype(np.float64)
    dark = scipy.signal.sosfilt(scipy.signal.butter(2, 2000.0, fs=SR, output="sos"), base, axis=0) * 0.5
    bright = scipy.signal.sosfilt(scipy.signal.butter(1, 1500.0, btype="highpass", fs=SR, output="sos"), base, axis=0) + base * 0.3
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), bright.astype(np.float32), SR, subtype="FLOAT")
    dark32 = dark.astype(np.float32)
    out = apply_dsp_step(dark32, SR, _step("reference_master", reference_path=str(ref), eq_strength=1.0, max_eq_boost_db=12.0))
    b_in, _ = measure_spectrum(dark32, SR)
    b_out, _ = measure_spectrum(out, SR)
    b_ref, _ = measure_spectrum(bright.astype(np.float32), SR)
    presence = 4
    assert abs(b_out[presence] - b_ref[presence]) < abs(b_in[presence] - b_ref[presence])
    assert measure_true_peak_dbtp(out, SR) <= -1.0 + 0.05
    with pytest.raises(Exception, match="not found"):
        _ = apply_dsp_step(dark32, SR, _step("reference_master", reference_path=str(tmp_path / "nope.wav")))


def test_full_mastering_pipeline_writes_file(tmp_path: Path) -> None:
    src = tmp_path / "mix.wav"
    sf.write(str(src), _music_like(5.0), SR, subtype="FLOAT")
    chain = [
        _step("highpass", cutoff_hz=30.0),
        _step("master_eq", low_shelf_db=1.5, high_shelf_db=2.0),
        _step("compressor", threshold_db=-20.0, ratio=2.0),
        _step("stereo_imager", width=1.1, mono_bass_hz=120.0),
        _step("true_peak_limiter", ceiling_dbtp=-1.0, target_lufs=-14.0),
        _step("dither", bits=24),
    ]
    from app.inference.protocol import AudioExportFormat

    res = run_dsp_pipeline(src, chain, tmp_path / "out.wav", export_format=AudioExportFormat.WAV_24)
    assert res.output_path.is_file()
    assert res.true_peak_dbtp <= -0.9
    assert abs(res.integrated_lufs - (-14.0)) < 1.5
    assert res.steps_applied == len(chain)


# ------------------------------------------------------------------ plan acceptance criteria (section 4.1)


def test_acceptance_limiter_hits_target_within_0_4_lu() -> None:
    for seed, target in ((31, -14.0), (32, -9.0)):
        x = _music_like(10.0, seed=seed)
        out = apply_dsp_step(x, SR, _step("true_peak_limiter", ceiling_dbtp=-1.0, target_lufs=target))
        lufs, _st, _lra = measure_loudness_bs1770(out, SR)
        assert abs(lufs - target) <= 0.4, (target, lufs)
        assert measure_true_peak_dbtp(out, SR) <= -1.0 + 0.05


def test_acceptance_mono_bass_120_kills_50hz_side_keeps_2khz() -> None:
    low = _sine(50.0, 0.3)
    high = _sine(2000.0, 0.3)
    side_in = np.stack([low, -low], axis=1).astype(np.float32)
    out_low = apply_dsp_step(side_in, SR, _step("stereo_imager", mono_bass_hz=120.0))
    side_low = 0.5 * (out_low[SR:, 0] - out_low[SR:, 1])
    assert _rms_db(side_low) < _rms_db(low[SR:]) - 24.0
    side_hi = np.stack([high, -high], axis=1).astype(np.float32)
    out_hi = apply_dsp_step(side_hi, SR, _step("stereo_imager", mono_bass_hz=120.0))
    side_h = 0.5 * (out_hi[SR:, 0] - out_hi[SR:, 1])
    assert abs(_rms_db(side_h) - _rms_db(high[SR:])) < 0.2


def test_acceptance_reference_master_halves_band_error(tmp_path: Path) -> None:
    import scipy.signal

    from app.audio_lab.mastering import reference_eq_curve

    base = _music_like(8.0, seed=41).astype(np.float64)
    # A realistic "dull mix" (6 dB/oct roll-off, ~11 dB down at 18 kHz) against a brighter reference.
    dark = scipy.signal.sosfilt(scipy.signal.butter(1, 5000.0, fs=SR, output="sos"), base, axis=0) * 0.5
    bright = base * 0.8
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), bright.astype(np.float32), SR, subtype="FLOAT")
    dark32 = dark.astype(np.float32)
    out = apply_dsp_step(dark32, SR, _step("reference_master", reference_path=str(ref), eq_strength=1.0, max_eq_boost_db=12.0, loudness_strength=0.0, stereo_strength=0.0))

    def band_err(sig: np.ndarray) -> float:
        _c, curve = reference_eq_curve(sig.astype(np.float32), bright.astype(np.float32), SR, strength=1.0, max_boost_db=60.0)
        return float(np.sqrt(np.mean(curve**2)))

    assert band_err(out) <= 0.5 * band_err(dark32)


def test_mono_bass_keeps_mid_side_phase_coherent() -> None:
    """A hard-left tone just above the crossover must stay on the left (no bleed into the right)."""
    tone = _sine(220.0, 0.3)
    hard_left = np.stack([tone, np.zeros_like(tone)], axis=1).astype(np.float32)
    out = apply_dsp_step(hard_left, SR, _step("stereo_imager", mono_bass_hz=110.0))
    # Below the crossover the bass is folded to mono by design; at 2x the crossover bleed must stay small.
    assert _rms_db(out[SR:, 1]) < _rms_db(out[SR:, 0]) - 20.0
