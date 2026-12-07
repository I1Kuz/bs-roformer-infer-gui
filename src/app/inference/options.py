from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from app.core.validation import ContractValidationError
from app.models.contracts import ModelSpec


@dataclass(frozen=True, slots=True)
class RoFormerOptions:
    chunk_preset: str = "auto"
    roformer_overlap: int = 4


@dataclass(frozen=True, slots=True)
class DemucsOptions:
    segment_sec: float = 7.8
    demucs_overlap: float = 0.25
    shifts: int = 1
    seed: int | None = None


@dataclass(frozen=True, slots=True)
class Mdx23cOptions:
    chunk_samples: int = 485100
    mdx_overlap: int = 2
    tta: bool = False


@dataclass(frozen=True, slots=True)
class ScNetOptions:
    chunk_samples: int = 485100
    scnet_overlap: int = 2


@dataclass(frozen=True, slots=True)
class OpenUnmixOptions:
    pass


type TypedOptions = (
    RoFormerOptions
    | DemucsOptions
    | Mdx23cOptions
    | ScNetOptions
    | OpenUnmixOptions
)


def validate_model_options(
    spec: ModelSpec,
    raw_options: Mapping[str, object] | None = None,
) -> MappingProxyType[str, int | float | bool | str | None]:
    """Validates raw options against spec.parameter_schema, rejecting unknown keys."""
    raw = raw_options or {}
    unknown = set(raw.keys()) - set(spec.parameter_schema.keys())
    if unknown:
        raise ContractValidationError(
            "UNKNOWN_PARAMETER",
            f"Unknown parameter(s) for model {spec.id!r}: {sorted(unknown)}",
        )

    validated: dict[str, int | float | bool | str | None] = {}
    for key, field_spec in spec.parameter_schema.items():
        if key in raw:
            validated[key] = field_spec.validate_value(raw[key], key)
        else:
            validated[key] = field_spec.default
    return MappingProxyType(validated)


def _require_option_str(validated: Mapping[str, int | float | bool | str | None], key: str) -> str:
    if key not in validated:
        raise ContractValidationError("MISSING_SCHEMA_PARAMETER", f"Model parameter_schema missing {key!r}")
    val = validated[key]
    if not isinstance(val, str):
        raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{key!r} must be a string")
    return val


def _require_option_int(validated: Mapping[str, int | float | bool | str | None], key: str) -> int:
    if key not in validated:
        raise ContractValidationError("MISSING_SCHEMA_PARAMETER", f"Model parameter_schema missing {key!r}")
    val = validated[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{key!r} must be an int")
    return val


def _require_option_float(validated: Mapping[str, int | float | bool | str | None], key: str) -> float:
    if key not in validated:
        raise ContractValidationError("MISSING_SCHEMA_PARAMETER", f"Model parameter_schema missing {key!r}")
    val = validated[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{key!r} must be a float")
    return float(val)


def _require_option_bool(validated: Mapping[str, int | float | bool | str | None], key: str) -> bool:
    if key not in validated:
        raise ContractValidationError("MISSING_SCHEMA_PARAMETER", f"Model parameter_schema missing {key!r}")
    val = validated[key]
    if not isinstance(val, bool):
        raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{key!r} must be a bool")
    return val


def build_typed_options(
    spec: ModelSpec,
    raw_options: Mapping[str, object] | None = None,
) -> TypedOptions:
    """Validates raw_options against spec.parameter_schema and builds an immutable TypedOptions."""
    validated = validate_model_options(spec, raw_options)
    arch = spec.architecture

    if arch in ("bs_roformer", "mel_band_roformer"):
        return RoFormerOptions(
            chunk_preset=_require_option_str(validated, "chunk_preset"),
            roformer_overlap=_require_option_int(validated, "roformer_overlap"),
        )
    if arch in ("htdemucs", "htdemucs_ft", "htdemucs_6s"):
        seed: int | None = None
        if "seed" in validated and validated["seed"] is not None:
            seed = _require_option_int(validated, "seed")
        return DemucsOptions(
            segment_sec=_require_option_float(validated, "segment_sec"),
            demucs_overlap=_require_option_float(validated, "demucs_overlap"),
            shifts=_require_option_int(validated, "shifts"),
            seed=seed,
        )
    if arch == "mdx23c":
        return Mdx23cOptions(
            chunk_samples=_require_option_int(validated, "chunk_samples"),
            mdx_overlap=_require_option_int(validated, "mdx_overlap"),
            tta=_require_option_bool(validated, "tta"),
        )
    if arch == "scnet":
        return ScNetOptions(
            chunk_samples=_require_option_int(validated, "chunk_samples"),
            scnet_overlap=_require_option_int(validated, "scnet_overlap"),
        )
    if arch == "open_unmix":
        return OpenUnmixOptions()

    raise ContractValidationError("UNSUPPORTED_ARCHITECTURE", f"Cannot build typed options for {arch!r}")
