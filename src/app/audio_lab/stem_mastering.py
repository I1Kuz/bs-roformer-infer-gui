"""Stem-aware mastering recipes (thin-GUI safe): per-stem DSP + a master bus, chosen by stem name."""

from __future__ import annotations

from collections.abc import Iterable

from app.audio_lab.contracts import DspStepSpec
from app.audio_lab.mastering_plan import delivery_profile

_VOCAL = ("vocal", "voice", "lead", "backing", "speech")
_DRUMS = ("drum", "kick", "snare", "hihat", "cymbal", "percussion", "toms")
_BASS = ("bass",)


def stem_family(stem: str) -> str:
    """Classifies a stem name into vocals / drums / bass / music."""
    name = stem.casefold()
    if any(k in name for k in _VOCAL):
        return "vocals"
    if any(k in name for k in _DRUMS):
        return "drums"
    if any(k in name for k in _BASS):
        return "bass"
    return "music"


def _spec(op: str, **params: object) -> DspStepSpec:
    return DspStepSpec.from_dict({"operation": op, "params": params})


def stem_recipe(family: str) -> list[DspStepSpec]:
    if family == "vocals":
        return [
            _spec("highpass", cutoff_hz=80.0, remove_dc=True),
            _spec("deesser", center_hz=6500.0, threshold_db=-30.0, max_reduction_db=-6.0),
            _spec("compressor", threshold_db=-20.0, ratio=2.5, attack_ms=8.0, release_ms=120.0, knee_db=6.0, makeup_db=1.0),
        ]
    if family == "drums":
        return [
            _spec("compressor", threshold_db=-16.0, ratio=3.0, attack_ms=20.0, release_ms=100.0, knee_db=4.0, makeup_db=1.5),
            _spec("saturator", drive_db=2.0, mode="soft_clip", mix=0.5),
        ]
    if family == "bass":
        return [
            _spec("highpass", cutoff_hz=30.0, remove_dc=True),
            _spec("stereo_imager", width=0.0),
            _spec("compressor", threshold_db=-18.0, ratio=3.0, attack_ms=25.0, release_ms=180.0, knee_db=6.0, makeup_db=1.0),
        ]
    return [
        _spec("highpass", cutoff_hz=35.0, remove_dc=True),
        _spec("stereo_imager", width=1.15, mono_bass_hz=120.0),
    ]


def bus_recipe(profile_id: str) -> list[DspStepSpec]:
    prof = delivery_profile(profile_id)
    return [
        _spec("compressor", threshold_db=-18.0, ratio=1.5, attack_ms=30.0, release_ms=250.0, knee_db=8.0),
        _spec("true_peak_limiter", ceiling_dbtp=prof.ceiling_dbtp, target_lufs=prof.target_lufs),
    ]


def build_stem_master_plan(stems: Iterable[str], profile_id: str) -> dict[str, object]:
    """Returns ``{"stems": {name: {family, steps}}, "bus": steps, "profile": {...}}`` as plain dicts."""
    per: dict[str, object] = {}
    for name in stems:
        fam = stem_family(name)
        per[name] = {"family": fam, "steps": [s.to_dict() for s in stem_recipe(fam)]}
    if not per:
        raise ValueError("Stem mastering needs at least one stem")
    return {
        "stems": per,
        "bus": [s.to_dict() for s in bus_recipe(profile_id)],
        "profile": delivery_profile(profile_id).to_dict(),
    }
