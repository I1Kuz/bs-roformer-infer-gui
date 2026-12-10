"""MS2: auto-suggested mastering plans, curated presets and stem-aware mastering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.audio_lab.analyzer import measure_true_peak_dbtp
from app.audio_lab.contracts import ANALYSIS_VERSION, AudioAnalysisReport, DspStepSpec
from app.audio_lab.dsp import run_stem_master_pipeline
from app.audio_lab.mastering_plan import APOLLO_MODEL_ID, DELIMIT_MODEL_ID, suggest_mastering_plan
from app.audio_lab.stem_mastering import build_stem_master_plan, bus_recipe, stem_family, stem_recipe
from app.core.validation import ContractValidationError
from app.inference.chains import ChainSpec, load_builtin_chains
from app.inference.contracts import InputFingerprint

SR = 44100


def _report(**over: object) -> AudioAnalysisReport:
    base: dict[str, object] = {
        "analysis_version": ANALYSIS_VERSION,
        "file_path": "x.wav",
        "input_fingerprint": InputFingerprint(size_bytes=1, sha256="c" * 64),
        "duration_sec": 180.0,
        "sample_rate": 44100,
        "channels": 2,
        "integrated_lufs": -16.0,
        "short_term_max_lufs": -12.0,
        "lra_lu": 6.0,
        "rms_dbfs": -18.0,
        "sample_peak_dbfs": -3.0,
        "true_peak_dbtp": -2.8,
        "clipped_samples": 0,
        "dc_offset": 0.0,
        "bpm": 120.0,
        "bpm_confidence": 0.8,
        "musical_key": "C major",
        "camelot_key": "8B",
        "key_confidence": 0.7,
        "leading_silence_sec": 0.0,
        "trailing_silence_sec": 0.0,
        "crest_factor_db": 12.0,
        "plr_lu": 13.0,
        "stereo_correlation": 0.6,
        "stereo_width_ratio": 0.4,
        "band_levels_db": (-12.0, -6.0, -7.0, -6.0, -14.0, -26.0),
        "high_freq_rolloff_hz": 19500.0,
    }
    base.update(over)
    return AudioAnalysisReport(**base)  # type: ignore[arg-type]


def _ops(steps: tuple[dict[str, object], ...]) -> list[str]:
    out: list[str] = []
    for st in steps:
        if st["kind"] == "separate":
            out.append(str(st["model_id"]))
        else:
            out.append(str(st["dsp"]["operation"]))  # type: ignore[index]
    return out


def test_healthy_mix_gets_minimal_plan_ending_in_limiter() -> None:
    sugg = suggest_mastering_plan(_report())
    ops = _ops(sugg.steps)
    assert ops == ["stereo_imager", "true_peak_limiter"]
    lim = sugg.steps[-1]["dsp"]["params"]  # type: ignore[index]
    assert lim == {"ceiling_dbtp": -1.0, "target_lufs": -14.0, "lookahead_ms": 5.0, "release_ms": 80.0, "oversample": 4}
    assert [r["code"] for r in sugg.reasons] == ["mono_bass", "delivery_target"]


def test_damaged_master_triggers_restoration_and_cleanup_rules() -> None:
    rep = _report(
        clipped_samples=120,
        crest_factor_db=4.2,
        high_freq_rolloff_hz=15000.0,
        leading_silence_sec=1.2,
        dc_offset=0.01,
        stereo_correlation=-0.3,
    )
    sugg = suggest_mastering_plan(rep, profile_id="club")
    ops = _ops(sugg.steps)
    assert ops[:4] == [DELIMIT_MODEL_ID, APOLLO_MODEL_ID, "trim_silence", "highpass"]
    assert "stereo_imager" in ops and ops[-1] == "true_peak_limiter"
    codes = {r["code"] for r in sugg.reasons}
    assert {"clipped_or_overcompressed", "lossy_rolloff", "edge_silence", "dc_or_rumble", "phase_issue"} <= codes
    assert sugg.steps[-1]["dsp"]["params"]["target_lufs"] == -9.5  # type: ignore[index]
    no_ai = suggest_mastering_plan(rep, allow_ai_restoration=False)
    assert DELIMIT_MODEL_ID not in _ops(no_ai.steps)


def test_sub_rumble_tonal_and_dynamic_rules() -> None:
    rep = _report(band_levels_db=(-2.0, -8.0, -3.0, -12.0, -20.0, -45.0), crest_factor_db=16.0)
    ops = _ops(suggest_mastering_plan(rep, profile_id="apple").steps)
    assert ops[:3] == ["highpass", "master_eq", "compressor"]
    eq = suggest_mastering_plan(rep).steps[1]["dsp"]["params"]  # type: ignore[index]
    assert eq["low_mid_db"] == -1.5 and eq["high_shelf_db"] == 1.5


def test_unknown_profile_rejected() -> None:
    with pytest.raises(ContractValidationError):
        _ = suggest_mastering_plan(_report(), profile_id="vinyl")


def test_builtin_mastering_presets_load_and_validate() -> None:
    chains = {c.id: c for c in load_builtin_chains()}
    for cid in ("master_streaming_14", "master_club_9", "delimit_and_remaster", "mp3_rescue_and_master"):
        assert cid in chains
        assert isinstance(ChainSpec.from_dict(chains[cid].to_dict(), builtin=True), ChainSpec)
    club_last = chains["master_club_9"].steps[-1].to_dict()
    assert club_last["dsp"]["params"]["target_lufs"] == -9.5  # type: ignore[index]


def test_stem_family_and_plan() -> None:
    assert stem_family("Lead Vocals") == "vocals"
    assert stem_family("drums") == "drums"
    assert stem_family("bass") == "bass"
    assert stem_family("other") == "music"
    plan = build_stem_master_plan(["vocals", "drums", "bass", "other"], "streaming")
    stems = plan["stems"]
    assert isinstance(stems, dict) and set(stems) == {"vocals", "drums", "bass", "other"}
    assert [s.operation for s in stem_recipe("vocals")][1] == "deesser"
    assert bus_recipe("broadcast")[-1].params["target_lufs"] == -23.0
    with pytest.raises(ValueError):
        _ = build_stem_master_plan([], "streaming")


def test_stem_master_pipeline_sums_processes_and_limits(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    n = SR * 4
    t = np.arange(n) / SR
    vocals = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1) * 0.3
    bass = np.stack([np.sin(2 * np.pi * 55 * t), np.sin(2 * np.pi * 55 * t + 0.5)], axis=1) * 0.5
    drums = rng.standard_normal((n, 2)) * 0.1 * (np.sin(2 * np.pi * 2 * t) > 0.9)[:, None]
    paths: dict[str, Path] = {}
    for name, data in (("vocals", vocals), ("bass", bass), ("drums", drums)):
        paths[name] = tmp_path / f"{name}.wav"
        sf.write(str(paths[name]), data.astype(np.float32), SR, subtype="FLOAT")
    stem_steps = {name: stem_recipe(stem_family(name)) for name in paths}
    res = run_stem_master_pipeline(
        paths, stem_steps, bus_recipe("streaming"), tmp_path / "master.wav", processed_dir=tmp_path / "proc"
    )
    assert res.master.output_path.is_file()
    assert set(res.processed_stems) == {"vocals", "bass", "drums"}
    proc_bass, _sr = sf.read(str(res.processed_stems["bass"]), dtype="float32")
    np.testing.assert_allclose(proc_bass[:, 0], proc_bass[:, 1], atol=1e-5)  # bass made mono
    master, _ = sf.read(str(res.master.output_path), dtype="float32")
    assert measure_true_peak_dbtp(master, SR) <= -0.9
    assert abs(res.master.integrated_lufs - (-14.0)) < 1.5


def test_stem_master_rejects_empty(tmp_path: Path) -> None:
    from app.audio_lab.dsp import DspProcessingError

    with pytest.raises(DspProcessingError):
        _ = run_stem_master_pipeline({}, {}, [DspStepSpec("fade")], tmp_path / "x.wav")
