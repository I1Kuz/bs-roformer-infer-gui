"""Rule-based mastering chain suggestions from an AudioAnalysisReport (thin-GUI safe, deterministic)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import final

from app.audio_lab.contracts import AudioAnalysisReport, DspStepSpec
from app.audio_lab.dsp_schema import DELIVERY_PROFILES, DeliveryProfile
from app.core.validation import ContractValidationError

DELIMIT_MODEL_ID = "dynamic.pymss_engine.bs_roformer.becruily_delimit"
DELIMIT_STEM = "restored_audio_dynamics"
APOLLO_MODEL_ID = "dynamic.pymss_engine.apollo.apollo_lq_mp3_restoration"
APOLLO_STEM = "restored"

CREST_DELIMIT_DB = 5.5
ROLLOFF_LOSSY_HZ = 15500.0
EDGE_SILENCE_SEC = 0.35
DC_OFFSET_LIMIT = 0.005
SUB_RUMBLE_DB = 4.0


@final
@dataclass(frozen=True, slots=True)
class MasteringSuggestion:
    steps: tuple[dict[str, object], ...]
    reasons: tuple[dict[str, str], ...]
    profile: DeliveryProfile

    def to_dict(self) -> dict[str, object]:
        return {
            "steps": [dict(s) for s in self.steps],
            "reasons": [dict(r) for r in self.reasons],
            "profile": self.profile.to_dict(),
        }


def delivery_profile(profile_id: str) -> DeliveryProfile:
    for prof in DELIVERY_PROFILES:
        if prof.id == profile_id:
            return prof
    raise ContractValidationError("INVALID_VALUE", f"Unknown delivery profile: {profile_id!r}")


def _dsp(step_id: str, op: str, **params: object) -> dict[str, object]:
    spec = DspStepSpec.from_dict({"operation": op, "params": params})  # validates
    return {"kind": "dsp", "step_id": step_id, "dsp": spec.to_dict()}


def suggest_mastering_plan(
    report: AudioAnalysisReport,
    *,
    profile_id: str = "streaming",
    allow_ai_restoration: bool = True,
) -> MasteringSuggestion:
    """Builds an ordered chain (AI restoration -> clean-up -> tone -> dynamics -> width -> limiter).

    Every reason carries a stable ``code`` (for UI translation) and the ``step_id`` it explains.
    """
    profile = delivery_profile(profile_id)
    steps: list[dict[str, object]] = []
    reasons: list[dict[str, str]] = []

    def add(step: dict[str, object], code: str) -> None:
        steps.append(step)
        reasons.append({"code": code, "step_id": str(step["step_id"])})

    crushed = report.clipped_samples > 0 or 0.0 < report.crest_factor_db < CREST_DELIMIT_DB
    lossy = report.sample_rate >= 32000 and 0.0 < report.high_freq_rolloff_hz < ROLLOFF_LOSSY_HZ
    if allow_ai_restoration and crushed:
        add(
            {"kind": "separate", "step_id": "delimit", "model_id": DELIMIT_MODEL_ID, "stem_selector": DELIMIT_STEM},
            "clipped_or_overcompressed",
        )
    if allow_ai_restoration and lossy:
        add(
            {"kind": "separate", "step_id": "apollo_restore", "model_id": APOLLO_MODEL_ID, "stem_selector": APOLLO_STEM},
            "lossy_rolloff",
        )

    if report.leading_silence_sec > EDGE_SILENCE_SEC or report.trailing_silence_sec > EDGE_SILENCE_SEC:
        add(_dsp("trim_silence", "trim_silence", threshold_db=-55.0, pad_ms=80.0, fade_ms=20.0), "edge_silence")

    bands = report.band_levels_db
    rumble = len(bands) == 6 and bands[0] - bands[1] > SUB_RUMBLE_DB
    if abs(report.dc_offset) >= DC_OFFSET_LIMIT or rumble:
        add(_dsp("highpass", "highpass", cutoff_hz=30.0, remove_dc=True), "dc_or_rumble")

    if len(bands) == 6:
        eq: dict[str, object] = {}
        # Muddy: low-mid dominates high-mid by a wide margin.
        if bands[2] - bands[3] > 6.0:
            eq["low_mid_db"] = -1.5
        # Dull top: air far below presence (but not a lossy cut, Apollo handles that).
        if not lossy and bands[5] - bands[4] < -18.0:
            eq["high_shelf_db"] = 1.5
        # Thin: almost no low end relative to the mids.
        if bands[1] - bands[3] < -10.0:
            eq["low_shelf_db"] = 1.5
        if eq:
            add(_dsp("tone_eq", "master_eq", **eq), "tonal_balance")

    if report.crest_factor_db > 14.0:
        add(_dsp("glue_comp", "compressor", threshold_db=-20.0, ratio=2.0, attack_ms=30.0, release_ms=200.0, knee_db=6.0), "very_dynamic")

    if report.stereo_correlation < 0.0:
        add(_dsp("stereo_fix", "stereo_imager", width=0.7, mono_bass_hz=150.0), "phase_issue")
    elif report.channels >= 2 and report.stereo_width_ratio > 0.02:
        add(_dsp("mono_bass", "stereo_imager", width=1.0, mono_bass_hz=110.0), "mono_bass")

    add(
        _dsp("limiter", "true_peak_limiter", ceiling_dbtp=profile.ceiling_dbtp, target_lufs=profile.target_lufs),
        "delivery_target",
    )
    return MasteringSuggestion(steps=tuple(steps), reasons=tuple(reasons), profile=profile)
