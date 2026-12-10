from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import ClassVar, Literal, cast

from app.core.validation import (
    ContractValidationError,
    reject_unknown_keys,
    require_bool,
    require_dict,
    require_float,
    require_int,
    require_str,
)

SCHEMA_VERSION = 1

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,127}$")
_SAFE_TOKEN_RE = re.compile(r"^[a-zA-Z0-9._-]+$")
_STEM_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SEMVER_RE = re.compile(r"^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)$")
_DYNAMIC_REV_RE = re.compile(r"^dynamic-[0-9a-f]{8,64}$")
_LOCAL_REV_RE = re.compile(r"^local-[0-9a-f]{8,64}$")

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

BACKEND_SUPPORTED_ARCHITECTURES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "pymss_engine": frozenset(
            {
                "bs_roformer",
                "mel_band_roformer",
                "bs_roformer_hyperace",
                "bs_conformer",
                "mel_band_conformer",
                "mdx23c",
                "scnet",
                "bandit",
                "bandit_v2",
                "apollo",
                "vr",
            }
        ),
        "demucs_infer": frozenset({"htdemucs", "htdemucs_ft", "htdemucs_6s"}),
    }
)

ARCHITECTURE_SUPPORTED_PARAMETERS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "bs_roformer": frozenset({"chunk_preset", "roformer_overlap", "batch_size", "tta"}),
        "mel_band_roformer": frozenset({"chunk_preset", "roformer_overlap", "batch_size", "tta"}),
        "bs_roformer_hyperace": frozenset({"chunk_preset", "roformer_overlap", "batch_size", "tta"}),
        "bs_conformer": frozenset({"chunk_preset", "roformer_overlap", "batch_size", "tta"}),
        "mel_band_conformer": frozenset({"chunk_preset", "roformer_overlap", "batch_size", "tta"}),
        "htdemucs": frozenset({"segment_sec", "demucs_overlap", "shifts", "seed"}),
        "htdemucs_ft": frozenset({"segment_sec", "demucs_overlap", "shifts", "seed"}),
        "htdemucs_6s": frozenset({"segment_sec", "demucs_overlap", "shifts", "seed"}),
        "mdx23c": frozenset({"chunk_samples", "mdx_overlap", "tta", "batch_size"}),
        "scnet": frozenset({"chunk_samples", "scnet_overlap", "tta", "batch_size"}),
        "bandit": frozenset({"chunk_samples", "overlap_steps", "batch_size", "tta"}),
        "bandit_v2": frozenset({"chunk_samples", "overlap_steps", "batch_size", "tta"}),
        "apollo": frozenset({"chunk_samples", "overlap_steps", "batch_size"}),
        "vr": frozenset({"window_size", "aggression", "batch_size", "tta"}),
    }
)


class ModelSource(StrEnum):
    BUILTIN = "builtin"
    BACKEND_DYNAMIC = "backend_dynamic"
    LOCAL = "local"


class IntegrityLevel(StrEnum):
    SHA256 = "sha256"
    SIZE_ONLY = "size_only"


class WeightsState(StrEnum):
    PRESENT = "present"
    MISSING = "missing"
    PARTIAL = "partial"
    CORRUPTED = "corrupted"


class BackendState(StrEnum):
    AVAILABLE = "available"
    MISSING_DEPENDENCY = "missing_dependency"
    INCOMPATIBLE_RUNTIME = "incompatible_runtime"


class DeviceCompatibility(StrEnum):
    COMPATIBLE = "compatible"
    CPU_ONLY = "cpu_only"
    INSUFFICIENT_VRAM_WARNING = "insufficient_vram_warning"
    INCOMPATIBLE = "incompatible"


@dataclass(frozen=True, slots=True)
class AvailabilityState:
    weights_state: WeightsState
    backend_state: BackendState
    device_compatibility: DeviceCompatibility
    detail: str | None = None


def _check_windows_reserved(name: str, context: str) -> None:
    base = name.split(".", 1)[0].upper()
    if base in _WINDOWS_RESERVED_NAMES:
        raise ContractValidationError("RESERVED_NAME", f"{context} uses Windows reserved name: {name!r}")


def validate_model_id(model_id: str) -> str:
    if ".." in model_id or not _ID_RE.fullmatch(model_id):
        raise ContractValidationError("INVALID_IDENTIFIER", f"Invalid model id: {model_id!r}")
    _check_windows_reserved(model_id, "model_id")
    return model_id


def validate_safe_path_token(value: str, context: str) -> str:
    if (
        not value
        or ".." in value
        or "/" in value
        or "\\" in value
        or ":" in value
        or not _SAFE_TOKEN_RE.fullmatch(value)
    ):
        raise ContractValidationError("UNSAFE_PATH_TOKEN", f"Unsafe {context}: {value!r}")
    _check_windows_reserved(value, context)
    return value


def validate_stem_name(stem: str) -> str:
    if not _STEM_RE.fullmatch(stem):
        raise ContractValidationError("INVALID_STEM_NAME", f"Invalid stem name: {stem!r}")
    _check_windows_reserved(stem, "stem")
    return stem


def sanitize_track_stem(stem: str, *, max_length: int = 64) -> str:
    """Sanitizes an audio filename stem for safe directory naming on Windows."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .")
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned[:max_length].strip(" .")
    base = cleaned.split(".", 1)[0].upper() if cleaned else ""
    if not cleaned or base in _WINDOWS_RESERVED_NAMES:
        cleaned = f"track_{cleaned}" if cleaned else "track"
        cleaned = cleaned[:max_length].strip(" .")
    return cleaned


def validate_revision(revision: str, source: ModelSource) -> str:
    _ = validate_safe_path_token(revision, "revision")
    if source == ModelSource.BUILTIN:
        if not _SEMVER_RE.fullmatch(revision):
            raise ContractValidationError(
                "INVALID_REVISION", f"Builtin revision must be strict SemVer (X.Y.Z), got {revision!r}"
            )
    elif source == ModelSource.BACKEND_DYNAMIC:
        if not _DYNAMIC_REV_RE.fullmatch(revision):
            raise ContractValidationError(
                "INVALID_REVISION", f"Dynamic revision must match 'dynamic-<hex>', got {revision!r}"
            )
    elif source == ModelSource.LOCAL and not _LOCAL_REV_RE.fullmatch(revision):
        raise ContractValidationError(
            "INVALID_REVISION", f"Local revision must match 'local-<hex>', got {revision!r}"
        )
    return revision


def canonical_json_bytes(obj: object) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_canonical_json(obj: object) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


@dataclass(frozen=True, slots=True)
class DerivedOutputSpec:
    name: str
    operation: Literal["mixture_minus"]
    sources: tuple[str, ...]
    default_enabled: bool = True

    def __post_init__(self) -> None:
        _ = validate_stem_name(self.name)
        if self.operation != "mixture_minus":
            raise ContractValidationError("INVALID_VALUE", f"Unsupported derived operation: {self.operation!r}")
        if not self.sources:
            raise ContractValidationError("INVALID_VALUE", "derived_outputs.sources must not be empty")
        for s in self.sources:
            _ = validate_stem_name(s)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "operation": self.operation,
            "sources": list(self.sources),
            "default_enabled": self.default_enabled,
        }

    @classmethod
    def from_dict(cls, raw: object) -> DerivedOutputSpec:
        d = require_dict(raw, "derived_output")
        reject_unknown_keys(d, frozenset({"name", "operation", "sources", "default_enabled"}), "derived_output")
        name = require_str(d.get("name"), "derived_output.name")
        op_str = require_str(d.get("operation"), "derived_output.operation")
        if op_str != "mixture_minus":
            raise ContractValidationError("INVALID_VALUE", f"Unsupported derived operation: {op_str!r}")
        sources_raw = d.get("sources")
        if not isinstance(sources_raw, list):
            raise ContractValidationError("INVALID_TYPE", "derived_output.sources must be a list")
        sources = tuple(require_str(s, "derived_output.sources[]") for s in cast(list[object], sources_raw))
        default_enabled = require_bool(d.get("default_enabled", True), "derived_output.default_enabled")
        return cls(name=name, operation="mixture_minus", sources=sources, default_enabled=default_enabled)


@dataclass(frozen=True, slots=True)
class AudioContractSpec:
    native_sample_rate: int
    canonical_channels: Literal[1, 2]
    supported_channels: tuple[Literal["mono", "stereo"], ...]
    stereo_to_mono_policy: Literal["average", "reject"] = "average"
    length_tolerance_samples: int = 0

    def __post_init__(self) -> None:
        if self.native_sample_rate <= 0:
            raise ContractValidationError("INVALID_VALUE", "native_sample_rate must be > 0")
        if self.canonical_channels not in (1, 2):
            raise ContractValidationError("INVALID_VALUE", "canonical_channels must be 1 or 2")
        if not self.supported_channels:
            raise ContractValidationError("INVALID_VALUE", "supported_channels must not be empty")
        if len(set(self.supported_channels)) != len(self.supported_channels):
            raise ContractValidationError("INVALID_VALUE", "supported_channels must not contain duplicates")
        for ch in self.supported_channels:
            if ch not in ("mono", "stereo"):
                raise ContractValidationError("INVALID_VALUE", f"Unsupported channel label: {ch!r}")
        if self.stereo_to_mono_policy not in ("average", "reject"):
            raise ContractValidationError("INVALID_VALUE", f"Invalid stereo_to_mono_policy: {self.stereo_to_mono_policy!r}")
        if self.canonical_channels == 1 and "stereo" in self.supported_channels and self.stereo_to_mono_policy == "reject":
            raise ContractValidationError(
                "INVALID_VALUE",
                "supported_channels cannot include 'stereo' when canonical_channels=1 and stereo_to_mono_policy='reject'",
            )
        if self.length_tolerance_samples < 0:
            raise ContractValidationError("INVALID_VALUE", "length_tolerance_samples must be >= 0")

    def to_dict(self) -> dict[str, object]:
        return {
            "native_sample_rate": self.native_sample_rate,
            "canonical_channels": self.canonical_channels,
            "supported_channels": list(self.supported_channels),
            "stereo_to_mono_policy": self.stereo_to_mono_policy,
            "length_tolerance_samples": self.length_tolerance_samples,
        }

    @classmethod
    def from_dict(cls, raw: object) -> AudioContractSpec:
        d = require_dict(raw, "audio_contract")
        reject_unknown_keys(
            d,
            frozenset(
                {
                    "native_sample_rate",
                    "canonical_channels",
                    "supported_channels",
                    "stereo_to_mono_policy",
                    "length_tolerance_samples",
                }
            ),
            "audio_contract",
        )
        sr = require_int(d.get("native_sample_rate"), "audio_contract.native_sample_rate")
        ch = require_int(d.get("canonical_channels"), "audio_contract.canonical_channels")
        if ch == 1:
            ch_lit: Literal[1, 2] = 1
        elif ch == 2:
            ch_lit = 2
        else:
            raise ContractValidationError("INVALID_VALUE", "audio_contract.canonical_channels must be 1 or 2")
        supp_raw = d.get("supported_channels")
        if not isinstance(supp_raw, list):
            raise ContractValidationError("INVALID_TYPE", "audio_contract.supported_channels must be a list")
        supp: list[Literal["mono", "stereo"]] = []
        for item in cast(list[object], supp_raw):
            s = require_str(item, "audio_contract.supported_channels[]")
            if s == "mono":
                supp.append("mono")
            elif s == "stereo":
                supp.append("stereo")
            else:
                raise ContractValidationError("INVALID_VALUE", f"Invalid channel mode: {s!r}")
        s2m = require_str(d.get("stereo_to_mono_policy", "average"), "audio_contract.stereo_to_mono_policy")
        if s2m == "average":
            s2m_lit: Literal["average", "reject"] = "average"
        elif s2m == "reject":
            s2m_lit = "reject"
        else:
            raise ContractValidationError("INVALID_VALUE", f"Invalid stereo_to_mono_policy: {s2m!r}")
        tol = require_int(d.get("length_tolerance_samples", 0), "audio_contract.length_tolerance_samples")
        return cls(
            native_sample_rate=sr,
            canonical_channels=ch_lit,
            supported_channels=tuple(supp),
            stereo_to_mono_policy=s2m_lit,
            length_tolerance_samples=tol,
        )


@dataclass(frozen=True, slots=True)
class DeviceSupportSpec:
    supports_cuda: bool
    supports_cpu: bool
    measured_min_vram_gb: float | None = None

    def __post_init__(self) -> None:
        if not self.supports_cuda and not self.supports_cpu:
            raise ContractValidationError("INVALID_VALUE", "At least one of supports_cuda or supports_cpu must be True")
        if self.measured_min_vram_gb is not None:
            if not math.isfinite(self.measured_min_vram_gb) or self.measured_min_vram_gb < 0.0:
                raise ContractValidationError("INVALID_VALUE", "measured_min_vram_gb must be finite and >= 0, or None")
            object.__setattr__(self, "measured_min_vram_gb", float(self.measured_min_vram_gb))

    def to_dict(self) -> dict[str, object]:
        return {
            "supports_cuda": self.supports_cuda,
            "supports_cpu": self.supports_cpu,
            "measured_min_vram_gb": self.measured_min_vram_gb,
        }

    @classmethod
    def from_dict(cls, raw: object) -> DeviceSupportSpec:
        d = require_dict(raw, "device_support")
        reject_unknown_keys(d, frozenset({"supports_cuda", "supports_cpu", "measured_min_vram_gb"}), "device_support")
        cuda = require_bool(d.get("supports_cuda"), "device_support.supports_cuda")
        cpu = require_bool(d.get("supports_cpu"), "device_support.supports_cpu")
        vram_raw = d.get("measured_min_vram_gb")
        vram = None if vram_raw is None else require_float(vram_raw, "device_support.measured_min_vram_gb")
        return cls(supports_cuda=cuda, supports_cpu=cpu, measured_min_vram_gb=vram)


@dataclass(frozen=True, slots=True)
class ParameterFieldSpec:
    type: Literal["int", "float", "bool", "enum"]
    unit: str
    default: int | float | bool | str | None
    min: float | None = None
    max: float | None = None
    enum: tuple[str, ...] | None = None
    requires_reload: bool = False
    nullable: bool = False

    def __post_init__(self) -> None:
        if self.type not in ("int", "float", "bool", "enum"):
            raise ContractValidationError("INVALID_VALUE", f"Unsupported parameter type: {self.type!r}")
        if self.min is not None:
            if not math.isfinite(self.min):
                raise ContractValidationError("INVALID_VALUE", "min must be finite")
            object.__setattr__(self, "min", float(self.min))
        if self.max is not None:
            if not math.isfinite(self.max):
                raise ContractValidationError("INVALID_VALUE", "max must be finite")
            object.__setattr__(self, "max", float(self.max))
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ContractValidationError("INVALID_VALUE", f"min ({self.min}) > max ({self.max})")
        if self.type in ("bool", "enum") and (self.min is not None or self.max is not None):
            raise ContractValidationError("INVALID_VALUE", f"min/max are not valid for {self.type} parameter")
        if self.type == "enum":
            if not self.enum or len(set(self.enum)) != len(self.enum):
                raise ContractValidationError("INVALID_VALUE", "enum parameter requires non-empty unique enum values")
        elif self.enum is not None:
            raise ContractValidationError("INVALID_VALUE", f"enum list is not valid for {self.type} parameter")
        _ = self.validate_value(self.default, "default")

    def validate_value(self, value: object, name: str) -> int | float | bool | str | None:
        if value is None:
            if self.nullable:
                return None
            raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{name} must not be null")
        if self.type == "bool":
            if not isinstance(value, bool):
                raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{name} must be bool")
            return value
        if self.type == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{name} must be int")
            if self.min is not None and value < self.min:
                raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{name}={value} < min {self.min}")
            if self.max is not None and value > self.max:
                raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{name}={value} > max {self.max}")
            return value
        if self.type == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{name} must be float")
            fval = float(value)
            if not math.isfinite(fval):
                raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{name} must be finite")
            if self.min is not None and fval < self.min:
                raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{name}={fval} < min {self.min}")
            if self.max is not None and fval > self.max:
                raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{name}={fval} > max {self.max}")
            return fval
        # enum
        if not isinstance(value, str):
            raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{name} must be string")
        if self.enum is not None and value not in self.enum:
            raise ContractValidationError(
                "INVALID_PARAMETER_VALUE", f"{name}={value!r} not in allowed enum {self.enum}"
            )
        return value

    def to_dict(self) -> dict[str, object]:
        d: dict[str, object] = {
            "type": self.type,
            "unit": self.unit,
            "default": self.default,
            "min": self.min,
            "max": self.max,
            "enum": list(self.enum) if self.enum is not None else None,
            "requires_reload": self.requires_reload,
        }
        if self.nullable:
            d["nullable"] = True
        return d

    @classmethod
    def from_dict(cls, raw: object, context: str) -> ParameterFieldSpec:
        d = require_dict(raw, context)
        reject_unknown_keys(
            d,
            frozenset({"type", "unit", "default", "min", "max", "enum", "requires_reload", "nullable"}),
            context,
        )
        ptype = require_str(d.get("type"), f"{context}.type")
        if ptype == "int":
            ptype_lit: Literal["int", "float", "bool", "enum"] = "int"
        elif ptype == "float":
            ptype_lit = "float"
        elif ptype == "bool":
            ptype_lit = "bool"
        elif ptype == "enum":
            ptype_lit = "enum"
        else:
            raise ContractValidationError("INVALID_VALUE", f"Unsupported parameter type {ptype!r} in {context}")
        unit = require_str(d.get("unit"), f"{context}.unit")
        if "default" not in d:
            raise ContractValidationError("MISSING_FIELD", f"{context}.default is required")
        default_raw = d["default"]
        if default_raw is not None and not isinstance(default_raw, (int, float, bool, str)):
            raise ContractValidationError("INVALID_TYPE", f"{context}.default has invalid type")
        min_raw = d.get("min")
        max_raw = d.get("max")
        min_val = None if min_raw is None else require_float(min_raw, f"{context}.min")
        max_val = None if max_raw is None else require_float(max_raw, f"{context}.max")
        enum_raw = d.get("enum")
        enum_val: tuple[str, ...] | None = None
        if enum_raw is not None:
            if not isinstance(enum_raw, list):
                raise ContractValidationError("INVALID_TYPE", f"{context}.enum must be a list or null")
            enum_val = tuple(require_str(x, f"{context}.enum[]") for x in cast(list[object], enum_raw))
        requires_reload = require_bool(d.get("requires_reload", False), f"{context}.requires_reload")
        nullable = require_bool(d.get("nullable", False), f"{context}.nullable")
        return cls(
            type=ptype_lit,
            unit=unit,
            default=default_raw,
            min=min_val,
            max=max_val,
            enum=enum_val,
            requires_reload=requires_reload,
            nullable=nullable,
        )


@dataclass(frozen=True, slots=True)
class ModelPresetSpec:
    id: str
    label: str
    options: Mapping[str, int | float | bool | str | None]

    def __post_init__(self) -> None:
        _ = validate_safe_path_token(self.id, "preset.id")
        if not self.label.strip():
            raise ContractValidationError("INVALID_VALUE", "preset.label must not be empty")
        clean_opts: dict[str, int | float | bool | str | None] = {}
        for k, v in self.options.items():
            if not k.strip():
                raise ContractValidationError("INVALID_VALUE", "preset.options keys must be non-empty strings")
            if isinstance(v, float) and not math.isfinite(v):
                raise ContractValidationError("INVALID_VALUE", f"preset.options[{k}] must be finite")
            clean_opts[k] = v
        object.__setattr__(self, "options", MappingProxyType(clean_opts))

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "label": self.label,
            "options": dict(self.options),
        }

    @classmethod
    def from_dict(cls, raw: object) -> ModelPresetSpec:
        d = require_dict(raw, "preset")
        reject_unknown_keys(d, frozenset({"id", "label", "options"}), "preset")
        pid = require_str(d.get("id"), "preset.id")
        label = require_str(d.get("label"), "preset.label")
        opts = require_dict(d.get("options"), "preset.options")
        clean_opts: dict[str, int | float | bool | str | None] = {}
        for k, v in opts.items():
            if v is not None and not isinstance(v, (int, float, bool, str)):
                raise ContractValidationError("INVALID_TYPE", f"preset.options[{k}] has invalid scalar type")
            clean_opts[k] = v
        return cls(id=pid, label=label, options=MappingProxyType(clean_opts))


@dataclass(frozen=True, slots=True)
class BenchmarkRecord:
    preset_id: str
    device: str
    precision: str
    duration_sec: float
    segment_sec: float | None
    batch_size: int
    peak_vram_gb: float
    processing_time_sec: float
    # Optional provenance/telemetry (M4). Serialized only when set so older records keep their exact form.
    model_id: str | None = None
    spec_digest: str | None = None
    gpu_name: str | None = None
    driver_version: str | None = None
    torch_version: str | None = None
    app_version: str | None = None
    created_at: str | None = None
    load_time_sec: float | None = None
    peak_vram_reserved_gb: float | None = None
    peak_ram_gb: float | None = None
    options: Mapping[str, int | float | bool | str | None] | None = None

    _OPT_STR: ClassVar[tuple[str, ...]] = (
        "model_id",
        "spec_digest",
        "gpu_name",
        "driver_version",
        "torch_version",
        "app_version",
        "created_at",
    )
    _OPT_FLOAT: ClassVar[tuple[str, ...]] = ("load_time_sec", "peak_vram_reserved_gb", "peak_ram_gb")

    def __post_init__(self) -> None:
        for name in self._OPT_STR:
            val = getattr(self, name)
            if val is not None and (not isinstance(val, str) or not val.strip() or len(val) > 256):
                raise ContractValidationError("INVALID_VALUE", f"benchmark.{name} must be a non-empty short string")
        for name in self._OPT_FLOAT:
            val = getattr(self, name)
            if val is None:
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
                raise ContractValidationError("INVALID_VALUE", f"benchmark.{name} must be finite and >= 0")
            object.__setattr__(self, name, float(val))
        if self.options is not None:
            clean: dict[str, int | float | bool | str | None] = {}
            for k, v in cast(Mapping[str, object], self.options).items():
                if v is not None and not isinstance(v, (int, float, bool, str)):
                    raise ContractValidationError("INVALID_TYPE", f"benchmark.options[{k}] must be scalar or null")
                clean[str(k)] = v
            object.__setattr__(self, "options", MappingProxyType(clean))
        if not math.isfinite(self.duration_sec) or self.duration_sec <= 0.0:
            raise ContractValidationError("INVALID_VALUE", "benchmark.duration_sec must be > 0")
        object.__setattr__(self, "duration_sec", float(self.duration_sec))
        if self.segment_sec is not None:
            if not math.isfinite(self.segment_sec) or self.segment_sec <= 0.0:
                raise ContractValidationError("INVALID_VALUE", "benchmark.segment_sec must be > 0")
            object.__setattr__(self, "segment_sec", float(self.segment_sec))
        if self.batch_size < 1:
            raise ContractValidationError("INVALID_VALUE", "benchmark.batch_size must be >= 1")
        if not math.isfinite(self.peak_vram_gb) or self.peak_vram_gb < 0.0:
            raise ContractValidationError("INVALID_VALUE", "benchmark.peak_vram_gb must be >= 0")
        object.__setattr__(self, "peak_vram_gb", float(self.peak_vram_gb))
        if not math.isfinite(self.processing_time_sec) or self.processing_time_sec <= 0.0:
            raise ContractValidationError("INVALID_VALUE", "benchmark.processing_time_sec must be > 0")
        object.__setattr__(self, "processing_time_sec", float(self.processing_time_sec))

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "preset_id": self.preset_id,
            "device": self.device,
            "precision": self.precision,
            "duration_sec": self.duration_sec,
            "segment_sec": self.segment_sec,
            "batch_size": self.batch_size,
            "peak_vram_gb": self.peak_vram_gb,
            "processing_time_sec": self.processing_time_sec,
        }
        for name in (*self._OPT_STR, *self._OPT_FLOAT):
            val: object = getattr(self, name)
            if val is not None:
                out[name] = val
        if self.options is not None:
            out["options"] = dict(self.options)
        return out

    @classmethod
    def from_dict(cls, raw: object) -> BenchmarkRecord:
        d = require_dict(raw, "benchmark")
        reject_unknown_keys(
            d,
            frozenset(
                {
                    "preset_id",
                    "device",
                    "precision",
                    "duration_sec",
                    "segment_sec",
                    "batch_size",
                    "peak_vram_gb",
                    "processing_time_sec",
                    *cls._OPT_STR,
                    *cls._OPT_FLOAT,
                    "options",
                }
            ),
            "benchmark",
        )
        seg_raw = d.get("segment_sec")
        opt_str: dict[str, str | None] = {
            name: None if d.get(name) is None else require_str(d.get(name), f"benchmark.{name}") for name in cls._OPT_STR
        }
        opt_float: dict[str, float | None] = {
            name: None if d.get(name) is None else require_float(d.get(name), f"benchmark.{name}")
            for name in cls._OPT_FLOAT
        }
        options_raw = d.get("options")
        options = None if options_raw is None else require_dict(options_raw, "benchmark.options")
        return cls(
            preset_id=require_str(d.get("preset_id"), "benchmark.preset_id"),
            device=require_str(d.get("device"), "benchmark.device"),
            precision=require_str(d.get("precision"), "benchmark.precision"),
            duration_sec=require_float(d.get("duration_sec"), "benchmark.duration_sec"),
            segment_sec=None if seg_raw is None else require_float(seg_raw, "benchmark.segment_sec"),
            batch_size=require_int(d.get("batch_size"), "benchmark.batch_size"),
            peak_vram_gb=require_float(d.get("peak_vram_gb"), "benchmark.peak_vram_gb"),
            processing_time_sec=require_float(d.get("processing_time_sec"), "benchmark.processing_time_sec"),
            model_id=opt_str["model_id"],
            spec_digest=opt_str["spec_digest"],
            gpu_name=opt_str["gpu_name"],
            driver_version=opt_str["driver_version"],
            torch_version=opt_str["torch_version"],
            app_version=opt_str["app_version"],
            created_at=opt_str["created_at"],
            load_time_sec=opt_float["load_time_sec"],
            peak_vram_reserved_gb=opt_float["peak_vram_reserved_gb"],
            peak_ram_gb=opt_float["peak_ram_gb"],
            options=cast(Mapping[str, int | float | bool | str | None], options) if options is not None else None,
        )


@dataclass(frozen=True, slots=True)
class ArtifactSpec:
    role: Literal["weights", "config", "metadata"]
    filename: str
    size_bytes: int
    sha256: str | None
    provider: str
    urls: tuple[str, ...] = ()
    required: bool = True

    def __post_init__(self) -> None:
        if self.role not in ("weights", "config", "metadata"):
            raise ContractValidationError("INVALID_VALUE", f"Unsupported artifact role: {self.role!r}")
        _ = validate_safe_path_token(self.filename, "artifact.filename")
        if self.size_bytes < 0:
            raise ContractValidationError("INVALID_VALUE", "artifact.size_bytes must be >= 0")
        if self.sha256 is not None and not _SHA256_RE.fullmatch(self.sha256):
            raise ContractValidationError("INVALID_VALUE", f"artifact.sha256 must be 64 lowercase hex chars: {self.sha256!r}")
        if not self.provider.strip():
            raise ContractValidationError("INVALID_VALUE", "artifact.provider must not be empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role,
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "provider": self.provider,
            "urls": list(self.urls),
            "required": self.required,
        }

    @classmethod
    def from_dict(cls, raw: object) -> ArtifactSpec:
        d = require_dict(raw, "artifact")
        reject_unknown_keys(
            d,
            frozenset({"role", "filename", "size_bytes", "sha256", "provider", "urls", "required"}),
            "artifact",
        )
        role = require_str(d.get("role"), "artifact.role")
        if role == "weights":
            role_lit: Literal["weights", "config", "metadata"] = "weights"
        elif role == "config":
            role_lit = "config"
        elif role == "metadata":
            role_lit = "metadata"
        else:
            raise ContractValidationError("INVALID_VALUE", f"Invalid artifact role: {role!r}")
        sha_raw = d.get("sha256")
        sha = None if sha_raw is None else require_str(sha_raw, "artifact.sha256")
        urls_raw = d.get("urls", [])
        if not isinstance(urls_raw, list):
            raise ContractValidationError("INVALID_TYPE", "artifact.urls must be a list")
        urls = tuple(require_str(u, "artifact.urls[]") for u in cast(list[object], urls_raw))
        return cls(
            role=role_lit,
            filename=require_str(d.get("filename"), "artifact.filename"),
            size_bytes=require_int(d.get("size_bytes"), "artifact.size_bytes"),
            sha256=sha,
            provider=require_str(d.get("provider"), "artifact.provider"),
            urls=urls,
            required=require_bool(d.get("required", True), "artifact.required"),
        )


_MODEL_SPEC_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "id",
        "revision",
        "name",
        "architecture",
        "backend_id",
        "source",
        "integrity_level",
        "stems",
        "derived_outputs",
        "audio_contract",
        "device_support",
        "parameter_schema",
        "presets",
        "measured_benchmarks",
        "artifacts",
        "legacy_ids",
        "target_instrument_override",
    }
)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    schema_version: int
    id: str
    revision: str
    name: str
    architecture: str
    backend_id: str
    source: ModelSource
    integrity_level: IntegrityLevel
    stems: tuple[str, ...]
    derived_outputs: tuple[DerivedOutputSpec, ...]
    audio_contract: AudioContractSpec
    device_support: DeviceSupportSpec
    parameter_schema: Mapping[str, ParameterFieldSpec]
    presets: tuple[ModelPresetSpec, ...]
    measured_benchmarks: tuple[BenchmarkRecord, ...]
    artifacts: tuple[ArtifactSpec, ...]
    legacy_ids: tuple[str, ...] = field(default_factory=tuple)
    # Inference-relevant: participates in spec_digest, but is serialized only when set so the digest of
    # every spec without an override stays byte-identical (no schema_version bump, no cache invalidation).
    target_instrument_override: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError(
                "UNSUPPORTED_SCHEMA_VERSION",
                f"Unsupported ModelSpec schema_version={self.schema_version}, expected {SCHEMA_VERSION}",
            )
        _ = validate_model_id(self.id)
        _ = validate_revision(self.revision, self.source)
        if not self.name.strip():
            raise ContractValidationError("INVALID_VALUE", "ModelSpec.name must not be empty")
        if self.backend_id not in BACKEND_SUPPORTED_ARCHITECTURES:
            raise ContractValidationError(
                "UNKNOWN_BACKEND", f"Unsupported backend_id: {self.backend_id!r}"
            )
        supported_archs = BACKEND_SUPPORTED_ARCHITECTURES[self.backend_id]
        if self.architecture not in supported_archs:
            raise ContractValidationError(
                "UNSUPPORTED_BACKEND_ARCHITECTURE",
                f"Backend {self.backend_id!r} does not support architecture {self.architecture!r}",
            )
        if self.source == ModelSource.LOCAL and not self.id.startswith("local."):
            raise ContractValidationError("INVALID_IDENTIFIER", f"Local model id must start with 'local.': {self.id!r}")
        if self.source == ModelSource.BACKEND_DYNAMIC and not self.id.startswith("dynamic."):
            raise ContractValidationError(
                "INVALID_IDENTIFIER", f"Dynamic model id must start with 'dynamic.': {self.id!r}"
            )
        if self.source in (ModelSource.BUILTIN, ModelSource.LOCAL) and self.integrity_level != IntegrityLevel.SHA256:
            raise ContractValidationError(
                "INVALID_INTEGRITY_LEVEL",
                f"source={self.source.value!r} requires integrity_level='sha256'",
            )
        if not self.stems:
            raise ContractValidationError("INVALID_VALUE", "ModelSpec.stems must not be empty")
        stem_ci_set = {s.casefold() for s in self.stems}
        if len(stem_ci_set) != len(self.stems):
            raise ContractValidationError("INVALID_VALUE", "ModelSpec.stems must be unique (case-insensitive on Windows)")
        for s in self.stems:
            _ = validate_stem_name(s)

        stem_set = set(self.stems)
        derived_names_ci: set[str] = set()
        for d_out in self.derived_outputs:
            d_ci = d_out.name.casefold()
            if d_ci in stem_ci_set:
                raise ContractValidationError(
                    "DERIVED_NAME_COLLISION",
                    f"derived_outputs name {d_out.name!r} collides with ModelSpec.stems (case-insensitive on Windows)",
                )
            if d_ci in derived_names_ci:
                raise ContractValidationError(
                    "DERIVED_NAME_COLLISION",
                    f"Duplicate derived_outputs name (case-insensitive on Windows): {d_out.name!r}",
                )
            derived_names_ci.add(d_ci)
            unknown_sources = set(d_out.sources) - stem_set
            if unknown_sources:
                raise ContractValidationError(
                    "INVALID_DERIVED_SOURCE",
                    f"derived_outputs[{d_out.name!r}] references unknown stems: {sorted(unknown_sources)}",
                )

        for param_name in self.parameter_schema:
            if not param_name.strip():
                raise ContractValidationError("INVALID_VALUE", "parameter_schema keys must not be empty")
        supported_params = ARCHITECTURE_SUPPORTED_PARAMETERS.get(self.architecture)
        if supported_params is not None:
            unsupported = set(self.parameter_schema.keys()) - supported_params
            if unsupported:
                raise ContractValidationError(
                    "UNSUPPORTED_SCHEMA_PARAMETER",
                    f"Architecture {self.architecture!r} does not support parameter_schema key(s): {sorted(unsupported)}",
                )
        # Always copy backing mapping so external dict mutation cannot alter ModelSpec or spec_digest
        object.__setattr__(self, "parameter_schema", MappingProxyType(dict(self.parameter_schema)))

        # Validate presets against parameter_schema and ensure unique preset ids (case-insensitive)
        preset_ids_ci: set[str] = set()
        for preset in self.presets:
            pid_ci = preset.id.casefold()
            if pid_ci in preset_ids_ci:
                raise ContractValidationError("DUPLICATE_PRESET", f"Duplicate preset id: {preset.id!r}")
            preset_ids_ci.add(pid_ci)
            unknown_keys = set(preset.options.keys()) - set(self.parameter_schema.keys())
            if unknown_keys:
                raise ContractValidationError(
                    "UNKNOWN_PARAMETER",
                    f"Preset {preset.id!r} references unknown parameters: {sorted(unknown_keys)}",
                )
            for k, val in preset.options.items():
                _ = self.parameter_schema[k].validate_value(val, f"preset.{preset.id}.{k}")

        if len(set(self.legacy_ids)) != len(self.legacy_ids):
            raise ContractValidationError("INVALID_VALUE", "ModelSpec.legacy_ids must be unique")
        for legacy in self.legacy_ids:
            if not legacy.strip():
                raise ContractValidationError("INVALID_VALUE", "ModelSpec.legacy_ids entries must not be empty")
            if legacy == self.id:
                raise ContractValidationError("INVALID_VALUE", "ModelSpec.legacy_ids must not contain ModelSpec.id")

        if self.target_instrument_override is not None:
            tio = self.target_instrument_override.strip()
            if not tio or len(tio) > 64:
                raise ContractValidationError(
                    "INVALID_VALUE", "ModelSpec.target_instrument_override must be a non-empty string (<= 64 chars)"
                )
            if len(self.stems) != 1:
                raise ContractValidationError(
                    "INVALID_VALUE", "ModelSpec.target_instrument_override requires exactly one target stem"
                )
            object.__setattr__(self, "target_instrument_override", tio)

        if not self.artifacts:
            raise ContractValidationError("INVALID_VALUE", "ModelSpec.artifacts must not be empty")
        seen_filenames_ci: set[str] = set()
        has_weights = False
        for art in self.artifacts:
            fname_ci = art.filename.casefold()
            if fname_ci in seen_filenames_ci:
                raise ContractValidationError(
                    "DUPLICATE_ARTIFACT",
                    f"Duplicate artifact filename (case-insensitive on Windows) in ModelSpec: {art.filename!r}",
                )
            seen_filenames_ci.add(fname_ci)
            if art.role == "weights":
                has_weights = True
            if self.integrity_level == IntegrityLevel.SHA256 and art.required and (art.sha256 is None or art.size_bytes <= 0):
                raise ContractValidationError(
                    "MISSING_ARTIFACT_HASH",
                    f"Required artifact {art.filename!r} must provide sha256 and size_bytes > 0",
                )
        if not has_weights:
            raise ContractValidationError("MISSING_WEIGHTS_ARTIFACT", "ModelSpec.artifacts must include at least one weights artifact")

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "schema_version": self.schema_version,
            "id": self.id,
            "revision": self.revision,
            "name": self.name,
            "architecture": self.architecture,
            "backend_id": self.backend_id,
            "source": self.source.value,
            "integrity_level": self.integrity_level.value,
            "stems": list(self.stems),
            "derived_outputs": [d.to_dict() for d in self.derived_outputs],
            "audio_contract": self.audio_contract.to_dict(),
            "device_support": self.device_support.to_dict(),
            "parameter_schema": {k: v.to_dict() for k, v in self.parameter_schema.items()},
            "presets": [p.to_dict() for p in self.presets],
            "measured_benchmarks": [b.to_dict() for b in self.measured_benchmarks],
            "artifacts": [a.to_dict() for a in self.artifacts],
            "legacy_ids": list(self.legacy_ids),
        }
        if self.target_instrument_override is not None:
            out["target_instrument_override"] = self.target_instrument_override
        return out

    def spec_digest(self) -> str:
        return sha256_canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, raw: object) -> ModelSpec:
        d = require_dict(raw, "ModelSpec")
        reject_unknown_keys(d, _MODEL_SPEC_KEYS, "ModelSpec")
        schema_version = require_int(d.get("schema_version"), "ModelSpec.schema_version")
        if schema_version != SCHEMA_VERSION:
            raise ContractValidationError(
                "UNSUPPORTED_SCHEMA_VERSION",
                f"Unsupported ModelSpec schema_version={schema_version}, expected {SCHEMA_VERSION}",
            )

        source_str = require_str(d.get("source"), "ModelSpec.source")
        try:
            source = ModelSource(source_str)
        except ValueError as exc:
            raise ContractValidationError("INVALID_VALUE", f"Invalid ModelSpec.source: {source_str!r}") from exc

        integrity_str = require_str(d.get("integrity_level"), "ModelSpec.integrity_level")
        try:
            integrity = IntegrityLevel(integrity_str)
        except ValueError as exc:
            raise ContractValidationError(
                "INVALID_VALUE", f"Invalid ModelSpec.integrity_level: {integrity_str!r}"
            ) from exc

        stems_raw = d.get("stems")
        if not isinstance(stems_raw, list):
            raise ContractValidationError("INVALID_TYPE", "ModelSpec.stems must be a list")
        stems = tuple(require_str(s, "ModelSpec.stems[]") for s in cast(list[object], stems_raw))

        derived_raw = d.get("derived_outputs", [])
        if not isinstance(derived_raw, list):
            raise ContractValidationError("INVALID_TYPE", "ModelSpec.derived_outputs must be a list")
        derived = tuple(DerivedOutputSpec.from_dict(x) for x in cast(list[object], derived_raw))

        ps_raw = require_dict(d.get("parameter_schema", {}), "ModelSpec.parameter_schema")
        param_schema = {
            k: ParameterFieldSpec.from_dict(v, f"ModelSpec.parameter_schema.{k}") for k, v in ps_raw.items()
        }

        presets_raw = d.get("presets", [])
        if not isinstance(presets_raw, list):
            raise ContractValidationError("INVALID_TYPE", "ModelSpec.presets must be a list")
        presets = tuple(ModelPresetSpec.from_dict(p) for p in cast(list[object], presets_raw))

        bench_raw = d.get("measured_benchmarks", [])
        if not isinstance(bench_raw, list):
            raise ContractValidationError("INVALID_TYPE", "ModelSpec.measured_benchmarks must be a list")
        benchmarks = tuple(BenchmarkRecord.from_dict(b) for b in cast(list[object], bench_raw))

        artifacts_raw = d.get("artifacts")
        if not isinstance(artifacts_raw, list):
            raise ContractValidationError("INVALID_TYPE", "ModelSpec.artifacts must be a list")
        artifacts = tuple(ArtifactSpec.from_dict(a) for a in cast(list[object], artifacts_raw))

        legacy_raw = d.get("legacy_ids", [])
        if not isinstance(legacy_raw, list):
            raise ContractValidationError("INVALID_TYPE", "ModelSpec.legacy_ids must be a list")
        legacy_ids = tuple(require_str(x, "ModelSpec.legacy_ids[]") for x in cast(list[object], legacy_raw))

        tio_raw = d.get("target_instrument_override")
        tio = None if tio_raw is None else require_str(tio_raw, "ModelSpec.target_instrument_override")

        return cls(
            schema_version=schema_version,
            id=require_str(d.get("id"), "ModelSpec.id"),
            revision=require_str(d.get("revision"), "ModelSpec.revision"),
            name=require_str(d.get("name"), "ModelSpec.name"),
            architecture=require_str(d.get("architecture"), "ModelSpec.architecture"),
            backend_id=require_str(d.get("backend_id"), "ModelSpec.backend_id"),
            source=source,
            integrity_level=integrity,
            stems=stems,
            derived_outputs=derived,
            audio_contract=AudioContractSpec.from_dict(d.get("audio_contract")),
            device_support=DeviceSupportSpec.from_dict(d.get("device_support")),
            parameter_schema=MappingProxyType(param_schema),
            presets=presets,
            measured_benchmarks=benchmarks,
            artifacts=artifacts,
            legacy_ids=legacy_ids,
            target_instrument_override=tio,
        )
