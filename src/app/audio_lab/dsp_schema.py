"""Declarative parameter schema for Audio Lab DSP operations (thin-GUI safe: no numpy/scipy).

One table drives three things: validation of new mastering operations in ``contracts.py``,
the generic step editor in the WebView2 LAB (sliders/selects/toggles with EN/UK labels),
and delivery-profile presets for loudness targets.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, final

from app.core.validation import ContractValidationError, reject_unknown_keys

ParamKind = Literal["float", "int", "bool", "enum", "str", "path"]
ParamValue = int | float | bool | str


@final
@dataclass(frozen=True, slots=True)
class ParamRule:
    kind: ParamKind
    default: ParamValue | None
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str | int, ...] = ()
    optional: bool = False  # may be omitted / null (stored as absent)
    zero_disables: bool = False  # 0 is accepted outside [lo, hi] and means "off"
    step: float | None = None
    unit: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "default": self.default,
            "min": self.lo,
            "max": self.hi,
            "choices": list(self.choices),
            "optional": self.optional,
            "zero_disables": self.zero_disables,
            "step": self.step,
            "unit": self.unit,
        }


def _f(default: float | None, lo: float, hi: float, *, step: float = 0.1, unit: str = "", optional: bool = False, zero_disables: bool = False) -> ParamRule:
    return ParamRule("float", default, lo, hi, step=step, unit=unit, optional=optional, zero_disables=zero_disables)


# Built-in (classic) operations keep their hand-written validators in contracts.py; rules here
# only describe them for the UI editor.
_CLASSIC_RULES: dict[str, dict[str, ParamRule]] = {
    "trim_silence": {
        "threshold_db": _f(-50.0, -90.0, -5.0, step=1.0, unit="dBFS"),
        "pad_ms": _f(50.0, 0.0, 5000.0, step=5.0, unit="ms"),
        "fade_ms": _f(15.0, 0.0, 1000.0, step=1.0, unit="ms"),
        "mode": ParamRule("enum", "both", choices=("both", "leading", "trailing")),
    },
    "loudness_normalize": {
        "target_lufs": _f(-14.0, -36.0, -3.0, step=0.5, unit="LUFS"),
        "true_peak_ceiling_dbtp": _f(-1.0, -12.0, 0.0, step=0.1, unit="dBTP"),
    },
    "highpass": {
        "cutoff_hz": _f(30.0, 10.0, 500.0, step=1.0, unit="Hz"),
        "remove_dc": ParamRule("bool", True),
    },
    "noise_gate": {
        "threshold_db": _f(-45.0, -90.0, -5.0, step=1.0, unit="dBFS"),
        "range_db": _f(-24.0, -80.0, 0.0, step=1.0, unit="dB"),
        "attack_ms": _f(5.0, 0.5, 200.0, step=0.5, unit="ms"),
        "release_ms": _f(80.0, 5.0, 2000.0, step=5.0, unit="ms"),
    },
}

MASTERING_RULES: dict[str, dict[str, ParamRule]] = {
    "master_eq": {
        "low_shelf_db": _f(0.0, -12.0, 12.0, unit="dB"),
        "low_shelf_hz": _f(120.0, 80.0, 200.0, step=1.0, unit="Hz"),
        "low_mid_db": _f(0.0, -12.0, 12.0, unit="dB"),
        "low_mid_hz": _f(400.0, 250.0, 600.0, step=5.0, unit="Hz"),
        "high_mid_db": _f(0.0, -12.0, 12.0, unit="dB"),
        "high_mid_hz": _f(2500.0, 1500.0, 4000.0, step=10.0, unit="Hz"),
        "high_shelf_db": _f(0.0, -12.0, 12.0, unit="dB"),
        "high_shelf_hz": _f(10000.0, 6000.0, 14000.0, step=50.0, unit="Hz"),
        "tilt_db": _f(0.0, -6.0, 6.0, unit="dB"),
        "ms_mode": ParamRule("bool", False),
        "side_low_cut_hz": _f(0.0, 20.0, 300.0, step=1.0, unit="Hz", zero_disables=True),
        "side_high_boost_db": _f(0.0, -6.0, 6.0, unit="dB"),
    },
    "compressor": {
        "threshold_db": _f(-18.0, -40.0, 0.0, step=0.5, unit="dB"),
        "ratio": _f(2.0, 1.2, 12.0, step=0.1, unit=":1"),
        "attack_ms": _f(10.0, 1.0, 100.0, step=0.5, unit="ms"),
        "release_ms": _f(150.0, 20.0, 1000.0, step=5.0, unit="ms"),
        "knee_db": _f(6.0, 0.0, 12.0, step=0.5, unit="dB"),
        "makeup_db": _f(0.0, -6.0, 18.0, step=0.5, unit="dB"),
        "mix": _f(1.0, 0.0, 1.0, step=0.05),
    },
    "multiband_compressor": {
        "low_xover_hz": _f(150.0, 60.0, 400.0, step=5.0, unit="Hz"),
        "high_xover_hz": _f(3500.0, 1500.0, 8000.0, step=50.0, unit="Hz"),
        "low_threshold_db": _f(-20.0, -40.0, 0.0, step=0.5, unit="dB"),
        "low_ratio": _f(2.5, 1.0, 10.0, step=0.1, unit=":1"),
        "mid_threshold_db": _f(-18.0, -40.0, 0.0, step=0.5, unit="dB"),
        "mid_ratio": _f(2.0, 1.0, 10.0, step=0.1, unit=":1"),
        "high_threshold_db": _f(-20.0, -40.0, 0.0, step=0.5, unit="dB"),
        "high_ratio": _f(2.5, 1.0, 10.0, step=0.1, unit=":1"),
        "attack_ms": _f(10.0, 1.0, 100.0, step=0.5, unit="ms"),
        "release_ms": _f(150.0, 20.0, 1000.0, step=5.0, unit="ms"),
        "makeup_db": _f(0.0, -6.0, 12.0, step=0.5, unit="dB"),
    },
    "deesser": {
        "center_hz": _f(6500.0, 4000.0, 10000.0, step=50.0, unit="Hz"),
        "threshold_db": _f(-30.0, -50.0, 0.0, step=0.5, unit="dB"),
        "max_reduction_db": _f(-6.0, -18.0, 0.0, step=0.5, unit="dB"),
        "listen_sibilance": ParamRule("bool", False),
    },
    "saturator": {
        "drive_db": _f(3.0, 0.0, 12.0, step=0.1, unit="dB"),
        "mode": ParamRule("enum", "soft_clip", choices=("soft_clip", "tape_tanh")),
        "mix": _f(1.0, 0.0, 1.0, step=0.05),
        "oversample": ParamRule("int", 4, choices=(2, 4)),
    },
    "stereo_imager": {
        "width": _f(1.0, 0.0, 2.0, step=0.05),
        "mono_bass_hz": _f(0.0, 50.0, 200.0, step=1.0, unit="Hz", zero_disables=True),
    },
    "true_peak_limiter": {
        "ceiling_dbtp": _f(-1.0, -6.0, -0.1, step=0.1, unit="dBTP"),
        "target_lufs": _f(None, -24.0, -5.0, step=0.5, unit="LUFS", optional=True),
        "lookahead_ms": _f(5.0, 1.0, 10.0, step=0.5, unit="ms"),
        "release_ms": _f(80.0, 20.0, 500.0, step=5.0, unit="ms"),
        "oversample": ParamRule("int", 4, choices=(2, 4)),
    },
    "fade": {
        "fade_in_ms": _f(0.0, 0.0, 15000.0, step=10.0, unit="ms"),
        "fade_out_ms": _f(0.0, 0.0, 20000.0, step=10.0, unit="ms"),
        "curve": ParamRule("enum", "equal_power", choices=("linear", "equal_power", "s_curve")),
    },
    "dither": {
        "bits": ParamRule("int", 16, choices=(16, 24)),
        "seed": ParamRule("int", 0, lo=0, hi=2**31 - 1),
    },
    "reference_master": {
        "reference_path": ParamRule("path", ""),
        "eq_strength": _f(0.7, 0.0, 1.0, step=0.05),
        "loudness_strength": _f(1.0, 0.0, 1.0, step=0.05),
        "stereo_strength": _f(0.5, 0.0, 1.0, step=0.05),
        "ceiling_dbtp": _f(-1.0, -6.0, -0.1, step=0.1, unit="dBTP"),
        "max_eq_boost_db": _f(6.0, 3.0, 12.0, step=0.5, unit="dB"),
    },
}

# Operations executed inside an optional add-on environment (see app.models.addons).
ADDON_RULES: dict[str, dict[str, ParamRule]] = {
    "matchering_master": {
        "reference_path": ParamRule("path", ""),
    },
    "vst3_fx": {
        "plugin_path": ParamRule("path", ""),
        "parameters_json": ParamRule("str", "{}"),
        "mix": _f(1.0, 0.0, 1.0, step=0.05),
    },
    "audiosr_upscale": {
        "ddim_steps": ParamRule("int", 50, lo=10, hi=200),
        "guidance_scale": _f(3.5, 1.0, 10.0, step=0.5),
        "seed": ParamRule("int", 0, lo=0, hi=2**31 - 1),
    },
}

ADDON_OP_REQUIREMENTS: dict[str, str] = {
    "matchering_master": "matchering",
    "vst3_fx": "pedalboard",
    "audiosr_upscale": "audiosr",
}

ALL_RULES: dict[str, dict[str, ParamRule]] = {**_CLASSIC_RULES, **MASTERING_RULES, **ADDON_RULES}

_PATH_MAX = 1024


def validate_params_by_rules(op: str, raw: Mapping[str, object]) -> dict[str, ParamValue]:
    """Validates ``raw`` against the declarative rules of ``op``; fills defaults; omits null optionals."""
    rules = ALL_RULES.get(op)
    if rules is None:
        raise ContractValidationError("INVALID_VALUE", f"Unsupported DSP operation: {op!r}")
    reject_unknown_keys(raw, frozenset(rules), op)
    clean: dict[str, ParamValue] = {}
    for key, rule in rules.items():
        value = raw.get(key, rule.default)
        if value is None:
            if rule.optional:
                continue
            raise ContractValidationError("INVALID_VALUE", f"{op}.{key} is required")
        clean[key] = _coerce(op, key, rule, value)
    return clean


def _coerce(op: str, key: str, rule: ParamRule, value: object) -> ParamValue:
    name = f"{op}.{key}"
    if rule.kind == "bool":
        if not isinstance(value, bool):
            raise ContractValidationError("INVALID_TYPE", f"{name} must be true/false")
        return value
    if rule.kind in ("str", "path"):
        if not isinstance(value, str):
            raise ContractValidationError("INVALID_TYPE", f"{name} must be a string")
        text = value.strip()
        if rule.kind == "path":
            if not text:
                raise ContractValidationError("INVALID_VALUE", f"{name} is required")
            if len(text) > _PATH_MAX or "\x00" in text:
                raise ContractValidationError("INVALID_VALUE", f"{name} is not a valid path")
        elif len(text) > 65536:
            raise ContractValidationError("INVALID_VALUE", f"{name} is too long")
        return text
    if rule.kind == "enum":
        if not isinstance(value, str) or value not in rule.choices:
            raise ContractValidationError("INVALID_VALUE", f"{name} must be one of {list(rule.choices)}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError("INVALID_TYPE", f"{name} must be a number")
    num = float(value)
    if not math.isfinite(num):
        raise ContractValidationError("INVALID_VALUE", f"{name} must be finite")
    if rule.kind == "int":
        if num != int(num):
            raise ContractValidationError("INVALID_TYPE", f"{name} must be an integer")
        ival = int(num)
        if rule.choices and ival not in rule.choices:
            raise ContractValidationError("INVALID_VALUE", f"{name} must be one of {list(rule.choices)}")
        _check_range(name, rule, float(ival))
        return ival
    if rule.zero_disables and num == 0.0:
        return 0.0
    _check_range(name, rule, num)
    return num


def _check_range(name: str, rule: ParamRule, num: float) -> None:
    if (rule.lo is not None and num < rule.lo) or (rule.hi is not None and num > rule.hi):
        extra = " (or 0 to disable)" if rule.zero_disables else ""
        raise ContractValidationError("INVALID_VALUE", f"{name} must be in [{rule.lo}, {rule.hi}]{extra}")


# ---------------------------------------------------------------------------------------------
# Delivery profiles (loudness / ceiling targets)
# ---------------------------------------------------------------------------------------------


@final
@dataclass(frozen=True, slots=True)
class DeliveryProfile:
    id: str
    label: str
    target_lufs: float
    ceiling_dbtp: float

    def to_dict(self) -> dict[str, object]:
        return {"id": self.id, "label": self.label, "target_lufs": self.target_lufs, "ceiling_dbtp": self.ceiling_dbtp}


DELIVERY_PROFILES: tuple[DeliveryProfile, ...] = (
    DeliveryProfile("streaming", "Spotify / YouTube / Tidal", -14.0, -1.0),
    DeliveryProfile("apple", "Apple Music", -16.0, -1.0),
    DeliveryProfile("club", "Club / DJ", -9.5, -1.5),
    DeliveryProfile("broadcast", "EBU R128 Broadcast", -23.0, -1.0),
)

LOSSY_SAFE_CEILING_DBTP = -1.0


def lossy_headroom_warning(export_format: str, ceiling_dbtp: float) -> bool:
    """True when a lossy target (MP3) is combined with a ceiling above -1 dBTP (inter-sample overs after encoding)."""
    return export_format.upper().startswith("MP3") and ceiling_dbtp > LOSSY_SAFE_CEILING_DBTP


# ---------------------------------------------------------------------------------------------
# UI labels (EN / UK). Kept beside the rules so a new parameter cannot ship without a label.
# ---------------------------------------------------------------------------------------------

OP_LABELS: dict[str, tuple[str, str]] = {
    "trim_silence": ("Trim Silence", "Обрізка тиші"),
    "loudness_normalize": ("Loudness Normalize", "Нормалізація гучності"),
    "highpass": ("High-pass Filter", "Фільтр високих частот"),
    "noise_gate": ("Noise Gate", "Шумовий гейт"),
    "master_eq": ("Master EQ", "Мастер-еквалайзер"),
    "compressor": ("Bus Compressor", "Шинний компресор"),
    "multiband_compressor": ("Multiband Compressor", "Багатосмуговий компресор"),
    "deesser": ("De-Esser", "Деесер"),
    "saturator": ("Saturator / Soft Clip", "Сатуратор / м'який кліп"),
    "stereo_imager": ("Stereo Imager", "Стерео-імиджер"),
    "true_peak_limiter": ("True-Peak Limiter", "True-Peak лімітер"),
    "fade": ("Fade In / Out", "Фейд вхід / вихід"),
    "dither": ("TPDF Dither", "TPDF дизеринг"),
    "reference_master": ("Reference Master", "Мастеринг за референсом"),
    "matchering_master": ("Matchering 2.0", "Matchering 2.0"),
    "vst3_fx": ("VST3 Plugin", "VST3-плагін"),
    "audiosr_upscale": ("AudioSR Upscale (48 kHz)", "AudioSR апскейл (48 кГц)"),
}

PARAM_LABELS: dict[str, tuple[str, str]] = {
    "threshold_db": ("Threshold", "Поріг"),
    "pad_ms": ("Padding", "Запас"),
    "fade_ms": ("Fade", "Фейд"),
    "mode": ("Mode", "Режим"),
    "target_lufs": ("Target loudness", "Цільова гучність"),
    "true_peak_ceiling_dbtp": ("True-peak ceiling", "Стеля true peak"),
    "cutoff_hz": ("Cutoff", "Частота зрізу"),
    "remove_dc": ("Remove DC offset", "Прибрати DC-зсув"),
    "range_db": ("Range", "Діапазон"),
    "attack_ms": ("Attack", "Атака"),
    "release_ms": ("Release", "Відновлення"),
    "low_shelf_db": ("Low shelf", "Низька полиця"),
    "low_shelf_hz": ("Low shelf freq", "Частота низької полиці"),
    "low_mid_db": ("Low-mid", "Нижня середина"),
    "low_mid_hz": ("Low-mid freq", "Частота нижньої середини"),
    "high_mid_db": ("High-mid", "Верхня середина"),
    "high_mid_hz": ("High-mid freq", "Частота верхньої середини"),
    "high_shelf_db": ("High shelf (air)", "Висока полиця (повітря)"),
    "high_shelf_hz": ("High shelf freq", "Частота високої полиці"),
    "tilt_db": ("Tilt", "Нахил"),
    "ms_mode": ("Mid/Side mode", "Режим Mid/Side"),
    "side_low_cut_hz": ("Side low cut", "Зріз низу в Side"),
    "side_high_boost_db": ("Side high boost", "Підйом верху в Side"),
    "ratio": ("Ratio", "Співвідношення"),
    "knee_db": ("Knee", "Коліно"),
    "makeup_db": ("Make-up gain", "Компенсація гучності"),
    "mix": ("Dry/Wet mix", "Сухий/оброблений"),
    "low_xover_hz": ("Low crossover", "Нижній кросовер"),
    "high_xover_hz": ("High crossover", "Верхній кросовер"),
    "low_threshold_db": ("Low threshold", "Поріг низів"),
    "low_ratio": ("Low ratio", "Співвідношення низів"),
    "mid_threshold_db": ("Mid threshold", "Поріг середини"),
    "mid_ratio": ("Mid ratio", "Співвідношення середини"),
    "high_threshold_db": ("High threshold", "Поріг верхів"),
    "high_ratio": ("High ratio", "Співвідношення верхів"),
    "center_hz": ("Center frequency", "Центральна частота"),
    "max_reduction_db": ("Max reduction", "Макс. приглушення"),
    "listen_sibilance": ("Listen to sibilance", "Слухати сибілянти"),
    "drive_db": ("Drive", "Драйв"),
    "oversample": ("Oversampling", "Оверсемплінг"),
    "width": ("Stereo width", "Ширина стерео"),
    "mono_bass_hz": ("Mono bass below", "Моно-бас нижче"),
    "ceiling_dbtp": ("Ceiling", "Стеля"),
    "lookahead_ms": ("Look-ahead", "Попередній перегляд"),
    "fade_in_ms": ("Fade in", "Фейд на вході"),
    "fade_out_ms": ("Fade out", "Фейд на виході"),
    "curve": ("Curve", "Крива"),
    "bits": ("Target bit depth", "Цільова розрядність"),
    "seed": ("Random seed", "Зерно випадковості"),
    "reference_path": ("Reference track", "Референсний трек"),
    "eq_strength": ("EQ match strength", "Сила підгонки EQ"),
    "loudness_strength": ("Loudness match", "Підгонка гучності"),
    "stereo_strength": ("Stereo match", "Підгонка стерео"),
    "max_eq_boost_db": ("Max EQ correction", "Макс. корекція EQ"),
    "plugin_path": ("VST3 plugin file", "Файл VST3-плагіна"),
    "parameters_json": ("Plugin parameters (JSON)", "Параметри плагіна (JSON)"),
    "ddim_steps": ("Diffusion steps", "Кроки дифузії"),
    "guidance_scale": ("Guidance scale", "Сила керування"),
}

CHOICE_LABELS: dict[str, tuple[str, str]] = {
    "both": ("Both ends", "Обидва краї"),
    "leading": ("Start only", "Лише початок"),
    "trailing": ("End only", "Лише кінець"),
    "soft_clip": ("Soft clip", "М'який кліп"),
    "tape_tanh": ("Tape (tanh)", "Плівка (tanh)"),
    "linear": ("Linear", "Лінійна"),
    "equal_power": ("Equal power", "Рівна потужність"),
    "s_curve": ("S-curve", "S-крива"),
}


def dsp_schema_for_ui(language: str) -> dict[str, object]:
    """Returns the editor schema with labels in ``language`` ("en" / "uk")."""
    idx = 1 if language == "uk" else 0
    ops: dict[str, object] = {}
    for op, rules in ALL_RULES.items():
        ops[op] = {
            "label": OP_LABELS.get(op, (op, op))[idx],
            "addon": ADDON_OP_REQUIREMENTS.get(op),
            "params": [
                {
                    "key": key,
                    "label": PARAM_LABELS.get(key, (key, key))[idx],
                    **rule.to_dict(),
                    "choice_labels": {str(c): CHOICE_LABELS.get(str(c), (str(c), str(c)))[idx] for c in rule.choices},
                }
                for key, rule in rules.items()
            ],
        }
    return {"operations": ops, "delivery_profiles": [p.to_dict() for p in DELIVERY_PROFILES]}
