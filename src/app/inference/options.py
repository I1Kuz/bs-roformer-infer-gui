from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType

from app.core.validation import ContractValidationError
from app.models.contracts import ModelSpec, ParameterFieldSpec


@dataclass(frozen=True, slots=True)
class RoFormerOptions:
    chunk_preset: str = "auto"
    roformer_overlap: int = 4
    batch_size: int = 1
    tta: bool = False


@dataclass(frozen=True, slots=True)
class DemucsOptions:
    segment_sec: float = 7.8
    demucs_overlap: float = 0.25
    shifts: int = 1
    seed: int | None = None


@dataclass(frozen=True, slots=True)
class Mdx23cOptions:
    chunk_samples: int | None = None
    mdx_overlap: int | None = None
    tta: bool = False
    batch_size: int = 1


@dataclass(frozen=True, slots=True)
class ScNetOptions:
    chunk_samples: int | None = None
    scnet_overlap: int | None = None
    tta: bool = False
    batch_size: int = 1


@dataclass(frozen=True, slots=True)
class PyMssOptions:
    chunk_samples: int | None = None
    overlap_steps: int | None = None
    window_size: int = 512
    aggression: int = 5
    batch_size: int = 1
    tta: bool = False


type TypedOptions = (
    RoFormerOptions
    | DemucsOptions
    | Mdx23cOptions
    | ScNetOptions
    | PyMssOptions
)

_ROFORMER_ARCHES = frozenset(
    {
        "bs_roformer",
        "mel_band_roformer",
        "bs_roformer_hyperace",
        "bs_conformer",
        "mel_band_conformer",
    }
)

_ARCH_TO_OPTIONS_CLS: dict[str, type[TypedOptions]] = {
    "bs_roformer": RoFormerOptions,
    "mel_band_roformer": RoFormerOptions,
    "bs_roformer_hyperace": RoFormerOptions,
    "bs_conformer": RoFormerOptions,
    "mel_band_conformer": RoFormerOptions,
    "htdemucs": DemucsOptions,
    "htdemucs_ft": DemucsOptions,
    "htdemucs_6s": DemucsOptions,
    "mdx23c": Mdx23cOptions,
    "scnet": ScNetOptions,
    "bandit": PyMssOptions,
    "bandit_v2": PyMssOptions,
    "apollo": PyMssOptions,
    "vr": PyMssOptions,
}

_ARCH_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "bandit": frozenset({"chunk_samples", "overlap_steps", "batch_size", "tta"}),
    "bandit_v2": frozenset({"chunk_samples", "overlap_steps", "batch_size", "tta"}),
    "apollo": frozenset({"chunk_samples", "overlap_steps", "batch_size"}),
    "vr": frozenset({"window_size", "aggression", "batch_size", "tta"}),
}


LOAD_RUNTIME_OPTION_SCHEMA: Mapping[str, ParameterFieldSpec] = MappingProxyType(
    {
        "precision": ParameterFieldSpec(
            type="enum",
            unit="dtype",
            default="auto",
            enum=("auto", "fp32", "fp16", "bf16"),
        ),
    }
)


def validate_load_options(
    spec: ModelSpec,
    raw_load_options: Mapping[str, object] | None = None,
) -> MappingProxyType[str, int | float | bool | str | None]:
    """Validates load_options against runtime load schema and spec's requires_reload parameters."""
    reload_schema: dict[str, ParameterFieldSpec] = {
        key: field_spec
        for key, field_spec in spec.parameter_schema.items()
        if field_spec.requires_reload
    }
    combined_schema: dict[str, ParameterFieldSpec] = dict(LOAD_RUNTIME_OPTION_SCHEMA)
    for key, field_spec in reload_schema.items():
        combined_schema[key] = field_spec

    raw = raw_load_options or {}
    unknown = set(raw.keys()) - set(combined_schema.keys())
    if unknown:
        raise ContractValidationError(
            "UNKNOWN_LOAD_OPTION",
            f"Unknown load option(s) for model {spec.id!r}: {sorted(unknown)}",
        )

    validated: dict[str, int | float | bool | str | None] = {}
    for key, field_spec in combined_schema.items():
        if key in raw:
            validated[key] = field_spec.validate_value(raw[key], f"load_options.{key}")
        else:
            validated[key] = field_spec.default
    return MappingProxyType(validated)


def extract_load_options(
    spec: ModelSpec,
    model_options: Mapping[str, object],
    *,
    precision: str = "auto",
) -> MappingProxyType[str, int | float | bool | str | None]:
    """Extracts and validates load-scoped options (runtime load defaults + requires_reload params + precision)."""
    raw_reload: dict[str, object] = {
        key: model_options[key]
        for key, field_spec in spec.parameter_schema.items()
        if field_spec.requires_reload and key in model_options
    }
    if precision != "auto":
        raw_reload["precision"] = precision
    return validate_load_options(spec, raw_reload)


def allowed_precisions(backend_id: str, device: str, *, cuda_available: bool) -> tuple[str, ...]:
    """Precisions the backend can honour on the device ('auto' first). CPU → auto/fp32 only;
    pymss CUDA autocast supports fp16/fp32 (no bf16); Demucs supports bf16 when the GPU does."""
    dev = device.strip().lower()
    on_cpu = dev == "cpu" or (dev in ("auto", "") and not cuda_available) or (dev.startswith("cuda") and not cuda_available)
    if on_cpu:
        return ("auto", "fp32")
    if backend_id == "pymss_engine":
        return ("auto", "fp16", "fp32")
    if backend_id == "demucs_infer":
        return ("auto", "fp32", "fp16", "bf16")
    return ("auto", "fp32")


def coerce_precision(requested: str, allowed: tuple[str, ...]) -> str:
    return requested if requested in allowed else "auto"


def get_supported_option_keys(architecture: str) -> frozenset[str]:
    if architecture in _ARCH_ALLOWED_KEYS:
        return _ARCH_ALLOWED_KEYS[architecture]
    cls = _ARCH_TO_OPTIONS_CLS.get(architecture)
    if cls is None:
        raise ContractValidationError("UNSUPPORTED_ARCHITECTURE", f"Unsupported architecture: {architecture!r}")
    return frozenset(f.name for f in fields(cls))


def validate_model_options(
    spec: ModelSpec,
    raw_options: Mapping[str, object] | None = None,
) -> MappingProxyType[str, int | float | bool | str | None]:
    """Validates raw options against spec.parameter_schema and architecture's supported options."""
    supported_keys = get_supported_option_keys(spec.architecture)
    unsupported_schema = set(spec.parameter_schema.keys()) - supported_keys
    if unsupported_schema:
        raise ContractValidationError(
            "UNSUPPORTED_SCHEMA_PARAMETER",
            f"Architecture {spec.architecture!r} does not support schema parameter(s): {sorted(unsupported_schema)}",
        )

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


def _optional_int(
    validated: Mapping[str, int | float | bool | str | None],
    key: str,
    default: int | None,
) -> int | None:
    if key not in validated or validated[key] is None:
        return default
    return _require_option_int(validated, key)


def _optional_bool(
    validated: Mapping[str, int | float | bool | str | None],
    key: str,
    default: bool,
) -> bool:
    if key not in validated:
        return default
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
    supported_keys = get_supported_option_keys(arch)
    unhandled = set(validated.keys()) - supported_keys
    if unhandled:
        raise ContractValidationError(
            "UNSUPPORTED_SCHEMA_PARAMETER",
            f"Typed options for {arch!r} cannot handle parameter(s): {sorted(unhandled)}",
        )

    if arch in _ROFORMER_ARCHES:
        batch_val = _optional_int(validated, "batch_size", 1)
        return RoFormerOptions(
            chunk_preset=_require_option_str(validated, "chunk_preset"),
            roformer_overlap=_require_option_int(validated, "roformer_overlap"),
            batch_size=1 if batch_val is None else batch_val,
            tta=_optional_bool(validated, "tta", False),
        )
    if arch in ("htdemucs", "htdemucs_ft", "htdemucs_6s"):
        return DemucsOptions(
            segment_sec=_require_option_float(validated, "segment_sec"),
            demucs_overlap=_require_option_float(validated, "demucs_overlap"),
            shifts=_require_option_int(validated, "shifts"),
            seed=_optional_int(validated, "seed", None),
        )
    if arch == "mdx23c":
        batch_val = _optional_int(validated, "batch_size", 1)
        return Mdx23cOptions(
            chunk_samples=_optional_int(validated, "chunk_samples", None),
            mdx_overlap=_optional_int(validated, "mdx_overlap", None),
            tta=_optional_bool(validated, "tta", False),
            batch_size=1 if batch_val is None else batch_val,
        )
    if arch == "scnet":
        batch_val = _optional_int(validated, "batch_size", 1)
        return ScNetOptions(
            chunk_samples=_optional_int(validated, "chunk_samples", None),
            scnet_overlap=_optional_int(validated, "scnet_overlap", None),
            tta=_optional_bool(validated, "tta", False),
            batch_size=1 if batch_val is None else batch_val,
        )
    if arch in ("bandit", "bandit_v2", "apollo", "vr"):
        batch_val = _optional_int(validated, "batch_size", 1)
        win_val = _optional_int(validated, "window_size", 512)
        agg_val = _optional_int(validated, "aggression", 5)
        return PyMssOptions(
            chunk_samples=_optional_int(validated, "chunk_samples", None),
            overlap_steps=_optional_int(validated, "overlap_steps", None),
            window_size=512 if win_val is None else win_val,
            aggression=5 if agg_val is None else agg_val,
            batch_size=1 if batch_val is None else batch_val,
            tta=_optional_bool(validated, "tta", False),
        )

    raise ContractValidationError("UNSUPPORTED_ARCHITECTURE", f"Cannot build typed options for {arch!r}")
