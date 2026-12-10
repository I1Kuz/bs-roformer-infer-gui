from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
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
from app.inference.options import build_typed_options, validate_load_options, validate_model_options
from app.inference.protocol import AudioExportFormat, InferenceDevice
from app.models.contracts import (
    SCHEMA_VERSION,
    ModelSpec,
    sanitize_track_stem,
    sha256_canonical_json,
    validate_model_id,
    validate_safe_path_token,
    validate_stem_name,
)

PROTOCOL_VERSION = 1
AUDIO_PIPELINE_VERSION = "1.0.0"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_UUID_OR_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,127}$")


class ConflictPolicy(StrEnum):
    NEW_RUN_DIR = "new_run_dir"
    SKIP_IF_COMPATIBLE = "skip_if_compatible"


class ClippingPolicy(StrEnum):
    WARN_ONLY = "warn_only"
    LINEAR_ATTENUATE = "linear_attenuate"


class SampleRateMode(StrEnum):
    MODEL_NATIVE = "model_native"
    SOURCE = "source"


class JobPhase(StrEnum):
    """Phase 2+ granular job lifecycle states (replaces legacy JobStatus during Phase 2 migration)."""

    PENDING = "Pending"
    PREPARING = "Preparing"
    SEPARATING = "Separating"
    EXPORTING = "Exporting"
    FINISHED = "Finished"
    FAILED = "Failed"
    CANCELLED = "Cancelled"


class AdapterState(StrEnum):
    UNLOADED = "unloaded"
    READY = "ready"
    POISONED = "poisoned"


@dataclass(frozen=True, slots=True)
class InputFingerprint:
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if self.size_bytes <= 0:
            raise ContractValidationError("INVALID_VALUE", "input_fingerprint.size_bytes must be > 0")
        if not _SHA256_RE.fullmatch(self.sha256):
            raise ContractValidationError("INVALID_VALUE", f"Invalid input sha256: {self.sha256!r}")

    def to_dict(self) -> dict[str, object]:
        return {"size_bytes": self.size_bytes, "sha256": self.sha256}

    @classmethod
    def from_dict(cls, raw: object) -> InputFingerprint:
        d = require_dict(raw, "input_fingerprint")
        reject_unknown_keys(d, frozenset({"size_bytes", "sha256"}), "input_fingerprint")
        return cls(
            size_bytes=require_int(d.get("size_bytes"), "input_fingerprint.size_bytes"),
            sha256=require_str(d.get("sha256"), "input_fingerprint.sha256"),
        )


@dataclass(frozen=True, slots=True)
class DevicePolicy:
    requested_device: InferenceDevice
    vram_limit_gb: float = 0.0
    # Requested compute precision; adapters resolve "auto" per backend/device. Serialized only when not "auto"
    # so existing snapshots/protocol payloads stay byte-identical.
    precision: str = "auto"

    def __post_init__(self) -> None:
        if not math.isfinite(self.vram_limit_gb) or self.vram_limit_gb < 0.0:
            raise ContractValidationError("INVALID_VALUE", "device_policy.vram_limit_gb must be finite and >= 0")
        if self.precision not in PRECISION_VALUES:
            raise ContractValidationError("INVALID_VALUE", f"device_policy.precision must be one of {PRECISION_VALUES}")

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "requested_device": self.requested_device.value,
            "vram_limit_gb": self.vram_limit_gb,
        }
        if self.precision != "auto":
            out["precision"] = self.precision
        return out

    @classmethod
    def from_dict(cls, raw: object) -> DevicePolicy:
        d = require_dict(raw, "device_policy")
        reject_unknown_keys(d, frozenset({"requested_device", "vram_limit_gb", "precision"}), "device_policy")
        dev_str = require_str(d.get("requested_device"), "device_policy.requested_device")
        try:
            dev = InferenceDevice(dev_str)
        except ValueError as exc:
            raise ContractValidationError("INVALID_VALUE", f"Invalid requested_device: {dev_str!r}") from exc
        vram = require_float(d.get("vram_limit_gb", 0.0), "device_policy.vram_limit_gb")
        precision = require_str(d.get("precision", "auto"), "device_policy.precision")
        return cls(requested_device=dev, vram_limit_gb=vram, precision=precision)


@dataclass(frozen=True, slots=True)
class ArtifactPolicy:
    offline_mode: bool = False

    def to_dict(self) -> dict[str, object]:
        return {"offline_mode": self.offline_mode}

    @classmethod
    def from_dict(cls, raw: object) -> ArtifactPolicy:
        d = require_dict(raw, "artifact_policy")
        reject_unknown_keys(d, frozenset({"offline_mode"}), "artifact_policy")
        return cls(offline_mode=require_bool(d.get("offline_mode", False), "artifact_policy.offline_mode"))


@dataclass(frozen=True, slots=True)
class ExportPolicy:
    format: AudioExportFormat = AudioExportFormat.WAV_32_FLOAT
    sample_rate_mode: SampleRateMode = SampleRateMode.MODEL_NATIVE
    conflict_policy: ConflictPolicy = ConflictPolicy.NEW_RUN_DIR
    clipping_policy: ClippingPolicy = ClippingPolicy.WARN_ONLY

    def to_dict(self) -> dict[str, object]:
        return {
            "format": self.format.value,
            "sample_rate_mode": self.sample_rate_mode.value,
            "conflict_policy": self.conflict_policy.value,
            "clipping_policy": self.clipping_policy.value,
        }

    @classmethod
    def from_dict(cls, raw: object) -> ExportPolicy:
        d = require_dict(raw, "export_policy")
        reject_unknown_keys(
            d,
            frozenset({"format", "sample_rate_mode", "conflict_policy", "clipping_policy"}),
            "export_policy",
        )
        try:
            fmt = AudioExportFormat(require_str(d.get("format"), "export_policy.format"))
            sr_mode = SampleRateMode(require_str(d.get("sample_rate_mode"), "export_policy.sample_rate_mode"))
            conflict = ConflictPolicy(require_str(d.get("conflict_policy"), "export_policy.conflict_policy"))
            clipping = ClippingPolicy(require_str(d.get("clipping_policy"), "export_policy.clipping_policy"))
        except ValueError as exc:
            raise ContractValidationError("INVALID_VALUE", str(exc)) from exc
        return cls(format=fmt, sample_rate_mode=sr_mode, conflict_policy=conflict, clipping_policy=clipping)


def _freeze_scalar_options(
    raw: Mapping[str, object],
    context: str,
) -> MappingProxyType[str, int | float | bool | str | None]:
    clean: dict[str, int | float | bool | str | None] = {}
    for k, v in raw.items():
        if not k.strip():
            raise ContractValidationError("INVALID_VALUE", f"{context} keys must be non-empty strings")
        if isinstance(v, float) and not math.isfinite(v):
            raise ContractValidationError("INVALID_VALUE", f"{context}[{k}] must be finite")
        if v is not None and not isinstance(v, (int, float, bool, str)):
            raise ContractValidationError("INVALID_TYPE", f"{context}[{k}] must be scalar or null")
        clean[k] = v
    return MappingProxyType(clean)


@dataclass(frozen=True, slots=True)
class OutputPolicy:
    base_dir: str
    safe_track_stem: str
    target_dir: str

    def __post_init__(self) -> None:
        if not self.base_dir.strip() or "\x00" in self.base_dir:
            raise ContractValidationError("INVALID_VALUE", "output_policy.base_dir is invalid")
        if not self.safe_track_stem.strip() or len(self.safe_track_stem) > 64:
            raise ContractValidationError("INVALID_VALUE", "output_policy.safe_track_stem invalid length")
        if not self.target_dir.strip() or "\x00" in self.target_dir:
            raise ContractValidationError("INVALID_VALUE", "output_policy.target_dir is invalid")
        base_resolved = Path(self.base_dir).resolve()
        target_resolved = Path(self.target_dir).resolve()
        if target_resolved.parent != base_resolved:
            raise ContractValidationError(
                "UNSAFE_PATH_TOKEN",
                "output_policy.target_dir must be a direct subdirectory inside base_dir",
            )
        _ = validate_safe_path_token(
            re.sub(r"[^a-zA-Z0-9._-]", "_", target_resolved.name),
            "output_policy.target_dir",
        )

    @classmethod
    def build(cls, base_dir: str, input_file: str, job_id: str) -> OutputPolicy:
        safe_stem = sanitize_track_stem(Path(input_file).stem)
        target = str(Path(base_dir) / f"{safe_stem}__{job_id}")
        return cls(base_dir=base_dir, safe_track_stem=safe_stem, target_dir=target)

    def to_dict(self) -> dict[str, object]:
        return {
            "base_dir": self.base_dir,
            "safe_track_stem": self.safe_track_stem,
            "target_dir": self.target_dir,
        }

    @classmethod
    def from_dict(cls, raw: object) -> OutputPolicy:
        d = require_dict(raw, "output_policy")
        reject_unknown_keys(d, frozenset({"base_dir", "safe_track_stem", "target_dir"}), "output_policy")
        return cls(
            base_dir=require_str(d.get("base_dir"), "output_policy.base_dir"),
            safe_track_stem=require_str(d.get("safe_track_stem"), "output_policy.safe_track_stem"),
            target_dir=require_str(d.get("target_dir"), "output_policy.target_dir"),
        )


PRECISION_VALUES: tuple[str, ...] = ("auto", "fp32", "fp16", "bf16")


def validate_export_stems(
    spec: ModelSpec,
    export_stems: tuple[str, ...],
    derived_outputs_enabled: tuple[str, ...],
) -> tuple[str, ...] | None:
    """Normalizes an export subset to spec order; returns None when it equals all stems (= default request)."""
    if len(set(export_stems)) != len(export_stems):
        raise ContractValidationError("INVALID_EXPORT_STEMS", "export_stems must not contain duplicates")
    unknown = set(export_stems) - set(spec.stems)
    if unknown:
        raise ContractValidationError("INVALID_EXPORT_STEMS", f"Unknown export stem(s): {sorted(unknown)}")
    if not export_stems and not derived_outputs_enabled:
        raise ContractValidationError(
            "INVALID_EXPORT_STEMS", "Nothing to export: select at least one stem or derived output"
        )
    ordered = tuple(s for s in spec.stems if s in export_stems)
    return None if ordered == spec.stems else ordered


def compute_request_digest(
    *,
    input_fingerprint: InputFingerprint,
    model_id: str,
    revision: str,
    spec_digest: str,
    model_options: Mapping[str, object],
    derived_outputs_enabled: tuple[str, ...],
    export_policy: ExportPolicy,
    audio_pipeline_version: str = AUDIO_PIPELINE_VERSION,
    export_stems: tuple[str, ...] | None = None,
) -> str:
    payload: dict[str, object] = {
        "input_fingerprint": input_fingerprint.to_dict(),
        "model_id": model_id,
        "revision": revision,
        "spec_digest": spec_digest,
        "model_options": dict(model_options),
        "derived_outputs_enabled": sorted(derived_outputs_enabled),
        "format": export_policy.format.value,
        "sample_rate_mode": export_policy.sample_rate_mode.value,
        "clipping_policy": export_policy.clipping_policy.value,
        "audio_pipeline_version": audio_pipeline_version,
    }
    # Only present when the user restricted exported stems, keeping digests of default requests unchanged.
    if export_stems is not None:
        payload["export_stems"] = sorted(export_stems)
    return sha256_canonical_json(payload)


def compute_result_compat_digest(
    *,
    input_fingerprint: InputFingerprint,
    model_id: str,
    revision: str,
    spec_digest: str,
    resolved_options: Mapping[str, object],
    resolved_device: str,
    precision: str,
    seed: int | None,
    derived_outputs_enabled: tuple[str, ...],
    export_policy: ExportPolicy,
    backend_runtime_version: str,
    audio_pipeline_version: str = AUDIO_PIPELINE_VERSION,
    export_stems: tuple[str, ...] | None = None,
) -> str:
    payload: dict[str, object] = {
        "input_fingerprint": input_fingerprint.to_dict(),
        "model_id": model_id,
        "revision": revision,
        "spec_digest": spec_digest,
        "resolved_options": dict(resolved_options),
        "resolved_device": resolved_device,
        "precision": precision,
        "seed": seed,
        "derived_outputs_enabled": sorted(derived_outputs_enabled),
        "format": export_policy.format.value,
        "sample_rate_mode": export_policy.sample_rate_mode.value,
        "clipping_policy": export_policy.clipping_policy.value,
        "audio_pipeline_version": audio_pipeline_version,
        "backend_runtime_version": backend_runtime_version,
    }
    # Strict equality: a result with more stems is NOT reused for a request of a subset (and vice versa).
    if export_stems is not None:
        payload["export_stems"] = sorted(export_stems)
    return sha256_canonical_json(payload)


_SNAPSHOT_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "job_id",
        "created_at",
        "input_file",
        "input_fingerprint",
        "model_spec_snapshot",
        "spec_digest",
        "model_options",
        "derived_outputs_enabled",
        "device_policy",
        "artifact_policy",
        "export_policy",
        "output_policy",
        "request_digest",
        "export_stems",
    }
)


@dataclass(frozen=True, slots=True)
class JobRequestSnapshot:
    schema_version: int
    job_id: str
    created_at: str
    input_file: str
    input_fingerprint: InputFingerprint
    model_spec_snapshot: ModelSpec
    spec_digest: str
    model_options: Mapping[str, int | float | bool | str | None]
    derived_outputs_enabled: tuple[str, ...]
    device_policy: DevicePolicy
    artifact_policy: ArtifactPolicy
    export_policy: ExportPolicy
    output_policy: OutputPolicy
    request_digest: str
    # None = export every model stem. Otherwise the subset of spec.stems written to disk; stems that feed an
    # enabled derived output are still computed (and used) even when not exported.
    export_stems: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError(
                "UNSUPPORTED_SCHEMA_VERSION",
                f"Unsupported JobRequestSnapshot schema_version={self.schema_version}",
            )
        if self.export_stems is not None:
            normalized = validate_export_stems(self.model_spec_snapshot, self.export_stems, self.derived_outputs_enabled)
            object.__setattr__(self, "export_stems", normalized)
        if not _UUID_OR_ID_RE.fullmatch(self.job_id):
            raise ContractValidationError("INVALID_IDENTIFIER", f"Invalid job_id: {self.job_id!r}")
        if not self.created_at.strip():
            raise ContractValidationError("INVALID_VALUE", "created_at must not be empty")
        if not self.input_file.strip():
            raise ContractValidationError("INVALID_VALUE", "input_file must not be empty")

        expected_target_name = f"{self.output_policy.safe_track_stem}__{self.job_id}"
        if Path(self.output_policy.target_dir).name != expected_target_name:
            raise ContractValidationError(
                "UNSAFE_PATH_TOKEN",
                f"output_policy.target_dir name must be {expected_target_name!r}",
            )

        actual_spec_digest = self.model_spec_snapshot.spec_digest()
        if self.spec_digest != actual_spec_digest:
            raise ContractValidationError(
                "DIGEST_MISMATCH",
                f"spec_digest mismatch: expected {actual_spec_digest}, got {self.spec_digest}",
            )

        validated_opts = validate_model_options(self.model_spec_snapshot, self.model_options)
        _ = build_typed_options(self.model_spec_snapshot, validated_opts)
        object.__setattr__(self, "model_options", validated_opts)

        if len(set(self.derived_outputs_enabled)) != len(self.derived_outputs_enabled):
            raise ContractValidationError("INVALID_DERIVED_OUTPUT", "derived_outputs_enabled must not contain duplicates")
        allowed_derived = {d.name for d in self.model_spec_snapshot.derived_outputs}
        unknown_derived = set(self.derived_outputs_enabled) - allowed_derived
        if unknown_derived:
            raise ContractValidationError(
                "INVALID_DERIVED_OUTPUT",
                f"Unknown derived output(s) requested: {sorted(unknown_derived)}",
            )

        expected_req_digest = compute_request_digest(
            input_fingerprint=self.input_fingerprint,
            model_id=self.model_spec_snapshot.id,
            revision=self.model_spec_snapshot.revision,
            spec_digest=self.spec_digest,
            model_options=validated_opts,
            derived_outputs_enabled=self.derived_outputs_enabled,
            export_policy=self.export_policy,
            export_stems=self.export_stems,
        )
        if self.request_digest != expected_req_digest:
            raise ContractValidationError(
                "DIGEST_MISMATCH",
                f"request_digest mismatch: expected {expected_req_digest}, got {self.request_digest}",
            )

    @classmethod
    def create(
        cls,
        *,
        job_id: str,
        created_at: str,
        input_file: str,
        input_fingerprint: InputFingerprint,
        model_spec: ModelSpec,
        raw_options: Mapping[str, object] | None,
        derived_outputs_enabled: tuple[str, ...],
        device_policy: DevicePolicy,
        artifact_policy: ArtifactPolicy,
        export_policy: ExportPolicy,
        base_output_dir: str,
        export_stems: tuple[str, ...] | None = None,
    ) -> JobRequestSnapshot:
        spec_digest = model_spec.spec_digest()
        validated_opts = validate_model_options(model_spec, raw_options)
        output_policy = OutputPolicy.build(base_output_dir, input_file, job_id)
        norm_export = (
            None
            if export_stems is None
            else validate_export_stems(model_spec, export_stems, derived_outputs_enabled)
        )
        req_digest = compute_request_digest(
            input_fingerprint=input_fingerprint,
            model_id=model_spec.id,
            revision=model_spec.revision,
            spec_digest=spec_digest,
            model_options=validated_opts,
            derived_outputs_enabled=derived_outputs_enabled,
            export_policy=export_policy,
            export_stems=norm_export,
        )
        return cls(
            schema_version=SCHEMA_VERSION,
            job_id=job_id,
            created_at=created_at,
            input_file=input_file,
            input_fingerprint=input_fingerprint,
            model_spec_snapshot=model_spec,
            spec_digest=spec_digest,
            model_options=validated_opts,
            derived_outputs_enabled=derived_outputs_enabled,
            device_policy=device_policy,
            artifact_policy=artifact_policy,
            export_policy=export_policy,
            output_policy=output_policy,
            request_digest=req_digest,
            export_stems=norm_export,
        )

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "created_at": self.created_at,
            "input_file": self.input_file,
            "input_fingerprint": self.input_fingerprint.to_dict(),
            "model_spec_snapshot": self.model_spec_snapshot.to_dict(),
            "spec_digest": self.spec_digest,
            "model_options": dict(self.model_options),
            "derived_outputs_enabled": list(self.derived_outputs_enabled),
            "device_policy": self.device_policy.to_dict(),
            "artifact_policy": self.artifact_policy.to_dict(),
            "export_policy": self.export_policy.to_dict(),
            "output_policy": self.output_policy.to_dict(),
            "request_digest": self.request_digest,
        }
        if self.export_stems is not None:
            out["export_stems"] = list(self.export_stems)
        return out

    @classmethod
    def from_dict(cls, raw: object) -> JobRequestSnapshot:
        d = require_dict(raw, "JobRequestSnapshot")
        reject_unknown_keys(d, _SNAPSHOT_KEYS, "JobRequestSnapshot")
        schema_version = require_int(d.get("schema_version"), "JobRequestSnapshot.schema_version")
        if schema_version != SCHEMA_VERSION:
            raise ContractValidationError(
                "UNSUPPORTED_SCHEMA_VERSION",
                f"Unsupported JobRequestSnapshot schema_version={schema_version}",
            )
        opts_raw = require_dict(d.get("model_options", {}), "JobRequestSnapshot.model_options")
        clean_opts: dict[str, int | float | bool | str | None] = {}
        for k, v in opts_raw.items():
            if v is not None and not isinstance(v, (int, float, bool, str)):
                raise ContractValidationError("INVALID_TYPE", f"model_options[{k}] must be scalar or null")
            clean_opts[k] = v

        derived_raw = d.get("derived_outputs_enabled", [])
        if not isinstance(derived_raw, list):
            raise ContractValidationError("INVALID_TYPE", "derived_outputs_enabled must be a list")
        derived = tuple(require_str(x, "derived_outputs_enabled[]") for x in cast(list[object], derived_raw))

        export_raw = d.get("export_stems")
        export_stems: tuple[str, ...] | None = None
        if export_raw is not None:
            if not isinstance(export_raw, list):
                raise ContractValidationError("INVALID_TYPE", "export_stems must be a list or null")
            export_stems = tuple(require_str(x, "export_stems[]") for x in cast(list[object], export_raw))

        return cls(
            schema_version=schema_version,
            job_id=require_str(d.get("job_id"), "JobRequestSnapshot.job_id"),
            created_at=require_str(d.get("created_at"), "JobRequestSnapshot.created_at"),
            input_file=require_str(d.get("input_file"), "JobRequestSnapshot.input_file"),
            input_fingerprint=InputFingerprint.from_dict(d.get("input_fingerprint")),
            model_spec_snapshot=ModelSpec.from_dict(d.get("model_spec_snapshot")),
            spec_digest=require_str(d.get("spec_digest"), "JobRequestSnapshot.spec_digest"),
            model_options=MappingProxyType(clean_opts),
            derived_outputs_enabled=derived,
            device_policy=DevicePolicy.from_dict(d.get("device_policy")),
            artifact_policy=ArtifactPolicy.from_dict(d.get("artifact_policy")),
            export_policy=ExportPolicy.from_dict(d.get("export_policy")),
            output_policy=OutputPolicy.from_dict(d.get("output_policy")),
            request_digest=require_str(d.get("request_digest"), "JobRequestSnapshot.request_digest"),
            export_stems=export_stems,
        )


@dataclass(frozen=True, slots=True)
class ExportedFileInfo:
    stem: str
    kind: Literal["stem", "derived"]
    path: str
    format: str
    sample_rate: int
    channels: int
    duration_samples: int
    peak: float
    size_bytes: int

    def __post_init__(self) -> None:
        _ = validate_stem_name(self.stem)
        if self.kind not in ("stem", "derived"):
            raise ContractValidationError("INVALID_VALUE", f"Invalid ExportedFileInfo.kind: {self.kind!r}")
        if not self.path.strip():
            raise ContractValidationError("INVALID_VALUE", "ExportedFileInfo.path must not be empty")
        if not self.format.strip():
            raise ContractValidationError("INVALID_VALUE", "ExportedFileInfo.format must not be empty")
        if self.sample_rate <= 0:
            raise ContractValidationError("INVALID_VALUE", "ExportedFileInfo.sample_rate must be > 0")
        if self.channels not in (1, 2):
            raise ContractValidationError("INVALID_VALUE", "ExportedFileInfo.channels must be 1 or 2")
        if self.duration_samples <= 0:
            raise ContractValidationError("INVALID_VALUE", "ExportedFileInfo.duration_samples must be > 0")
        if not math.isfinite(self.peak) or self.peak < 0.0:
            raise ContractValidationError("INVALID_VALUE", "ExportedFileInfo.peak must be finite and >= 0")
        if self.size_bytes <= 0:
            raise ContractValidationError("INVALID_VALUE", "ExportedFileInfo.size_bytes must be > 0")

    def to_dict(self) -> dict[str, object]:
        return {
            "stem": self.stem,
            "kind": self.kind,
            "path": self.path,
            "format": self.format,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_samples": self.duration_samples,
            "peak": self.peak,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(cls, raw: object) -> ExportedFileInfo:
        d = require_dict(raw, "ExportedFileInfo")
        reject_unknown_keys(
            d,
            frozenset({"stem", "kind", "path", "format", "sample_rate", "channels", "duration_samples", "peak", "size_bytes"}),
            "ExportedFileInfo",
        )
        kind = require_str(d.get("kind"), "ExportedFileInfo.kind")
        if kind == "stem":
            kind_lit: Literal["stem", "derived"] = "stem"
        elif kind == "derived":
            kind_lit = "derived"
        else:
            raise ContractValidationError("INVALID_VALUE", f"Invalid ExportedFileInfo.kind: {kind!r}")
        return cls(
            stem=require_str(d.get("stem"), "ExportedFileInfo.stem"),
            kind=kind_lit,
            path=require_str(d.get("path"), "ExportedFileInfo.path"),
            format=require_str(d.get("format"), "ExportedFileInfo.format"),
            sample_rate=require_int(d.get("sample_rate"), "ExportedFileInfo.sample_rate"),
            channels=require_int(d.get("channels"), "ExportedFileInfo.channels"),
            duration_samples=require_int(d.get("duration_samples"), "ExportedFileInfo.duration_samples"),
            peak=require_float(d.get("peak"), "ExportedFileInfo.peak"),
            size_bytes=require_int(d.get("size_bytes"), "ExportedFileInfo.size_bytes"),
        )


@dataclass(frozen=True, slots=True)
class RuntimeTelemetry:
    """Optional worker measurements (benchmark / measured VRAM). Every field may be missing on a given host."""

    load_time_sec: float | None = None
    processing_time_sec: float | None = None
    peak_vram_allocated_gb: float | None = None
    peak_vram_reserved_gb: float | None = None
    peak_ram_gb: float | None = None
    gpu_name: str | None = None
    driver_version: str | None = None
    torch_version: str | None = None

    _FLOAT_FIELDS: ClassVar[tuple[str, ...]] = (
        "load_time_sec",
        "processing_time_sec",
        "peak_vram_allocated_gb",
        "peak_vram_reserved_gb",
        "peak_ram_gb",
    )
    _STR_FIELDS: ClassVar[tuple[str, ...]] = ("gpu_name", "driver_version", "torch_version")

    def __post_init__(self) -> None:
        for name in self._FLOAT_FIELDS:
            val = getattr(self, name)
            if val is None:
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
                raise ContractValidationError("INVALID_VALUE", f"telemetry.{name} must be finite and >= 0")
            object.__setattr__(self, name, float(val))
        for name in self._STR_FIELDS:
            val = getattr(self, name)
            if val is not None and (not isinstance(val, str) or len(val) > 256):
                raise ContractValidationError("INVALID_VALUE", f"telemetry.{name} must be a short string")

    def merged(self, other: RuntimeTelemetry | None) -> RuntimeTelemetry:
        """Fills missing fields from other (e.g. load-time info into an inference result)."""
        if other is None:
            return self
        kwargs = {
            name: getattr(self, name) if getattr(self, name) is not None else getattr(other, name)
            for name in (*self._FLOAT_FIELDS, *self._STR_FIELDS)
        }
        return RuntimeTelemetry(**kwargs)

    def to_dict(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in (*self._FLOAT_FIELDS, *self._STR_FIELDS)
            if getattr(self, name) is not None
        }

    @classmethod
    def from_dict(cls, raw: object) -> RuntimeTelemetry:
        d = require_dict(raw, "telemetry")
        reject_unknown_keys(d, frozenset((*cls._FLOAT_FIELDS, *cls._STR_FIELDS)), "telemetry")
        kwargs: dict[str, object] = {}
        for name in cls._FLOAT_FIELDS:
            if d.get(name) is not None:
                kwargs[name] = require_float(d.get(name), f"telemetry.{name}")
        for name in cls._STR_FIELDS:
            if d.get(name) is not None:
                kwargs[name] = require_str(d.get(name), f"telemetry.{name}")
        return cls(**kwargs)  # pyright: ignore[reportArgumentType]


@dataclass(frozen=True, slots=True)
class JobResult:
    job_id: str
    status: Literal["Finished"]
    output_dir: str
    manifest_path: str
    resolved_device: str
    resolved_options: Mapping[str, object]
    source_sample_rate: int
    processing_sample_rate: int
    export_sample_rate: int
    attenuation_factor: float
    skipped_existing: bool
    reused_from_job_id: str | None
    created_files: tuple[ExportedFileInfo, ...]
    existing_files: tuple[ExportedFileInfo, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    telemetry: RuntimeTelemetry | None = None

    def __post_init__(self) -> None:
        if not _UUID_OR_ID_RE.fullmatch(self.job_id):
            raise ContractValidationError("INVALID_IDENTIFIER", f"Invalid JobResult.job_id: {self.job_id!r}")
        if self.status != "Finished":
            raise ContractValidationError("INVALID_VALUE", "JobResult.status must be 'Finished'")
        if self.source_sample_rate <= 0 or self.processing_sample_rate <= 0 or self.export_sample_rate <= 0:
            raise ContractValidationError("INVALID_VALUE", "Sample rates in JobResult must be > 0")
        if not math.isfinite(self.attenuation_factor) or self.attenuation_factor <= 0.0:
            raise ContractValidationError("INVALID_VALUE", "JobResult.attenuation_factor must be finite and > 0")
        if self.skipped_existing:
            if self.created_files:
                raise ContractValidationError("INVALID_VALUE", "created_files must be empty when skipped_existing is True")
            if not self.existing_files:
                raise ContractValidationError("INVALID_VALUE", "existing_files must not be empty when skipped_existing is True")
            if self.reused_from_job_id is None or not _UUID_OR_ID_RE.fullmatch(self.reused_from_job_id):
                raise ContractValidationError("INVALID_VALUE", "reused_from_job_id is required when skipped_existing is True")
        else:
            if self.existing_files:
                raise ContractValidationError("INVALID_VALUE", "existing_files must be empty when skipped_existing is False")
            if self.reused_from_job_id is not None:
                raise ContractValidationError("INVALID_VALUE", "reused_from_job_id must be None when skipped_existing is False")
            if not self.created_files:
                raise ContractValidationError("INVALID_VALUE", "created_files must not be empty when skipped_existing is False")
        for group_name, files in (("created_files", self.created_files), ("existing_files", self.existing_files)):
            stems_ci = [f.stem.casefold() for f in files]
            if len(set(stems_ci)) != len(stems_ci):
                raise ContractValidationError(
                    "INVALID_VALUE",
                    f"Duplicate stem (case-insensitive on Windows) in JobResult.{group_name}",
                )
            paths_ci = [Path(f.path).as_posix().casefold() for f in files]
            if len(set(paths_ci)) != len(paths_ci):
                raise ContractValidationError(
                    "INVALID_VALUE",
                    f"Duplicate output path (case-insensitive on Windows) in JobResult.{group_name}",
                )
        object.__setattr__(
            self,
            "resolved_options",
            _freeze_scalar_options(self.resolved_options, "JobResult.resolved_options"),
        )

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "job_id": self.job_id,
            "status": self.status,
            "output_dir": self.output_dir,
            "manifest_path": self.manifest_path,
            "resolved_device": self.resolved_device,
            "resolved_options": dict(self.resolved_options),
            "source_sample_rate": self.source_sample_rate,
            "processing_sample_rate": self.processing_sample_rate,
            "export_sample_rate": self.export_sample_rate,
            "attenuation_factor": self.attenuation_factor,
            "skipped_existing": self.skipped_existing,
            "reused_from_job_id": self.reused_from_job_id,
            "created_files": [f.to_dict() for f in self.created_files],
            "existing_files": [f.to_dict() for f in self.existing_files],
            "warnings": list(self.warnings),
        }
        if self.telemetry is not None:
            out["telemetry"] = self.telemetry.to_dict()
        return out

    @classmethod
    def from_dict(cls, raw: object) -> JobResult:
        d = require_dict(raw, "JobResult")
        reject_unknown_keys(
            d,
            frozenset(
                {
                    "job_id",
                    "status",
                    "output_dir",
                    "manifest_path",
                    "resolved_device",
                    "resolved_options",
                    "source_sample_rate",
                    "processing_sample_rate",
                    "export_sample_rate",
                    "attenuation_factor",
                    "skipped_existing",
                    "reused_from_job_id",
                    "created_files",
                    "existing_files",
                    "warnings",
                    "telemetry",
                }
            ),
            "JobResult",
        )
        status = require_str(d.get("status"), "JobResult.status")
        if status != "Finished":
            raise ContractValidationError("INVALID_VALUE", f"Invalid JobResult.status: {status!r}")
        created_raw = d.get("created_files", [])
        existing_raw = d.get("existing_files", [])
        warnings_raw = d.get("warnings", [])
        if not isinstance(created_raw, list) or not isinstance(existing_raw, list) or not isinstance(warnings_raw, list):
            raise ContractValidationError("INVALID_TYPE", "File/warning lists in JobResult must be lists")
        reused_raw = d.get("reused_from_job_id")
        reused = None if reused_raw is None else require_str(reused_raw, "JobResult.reused_from_job_id")
        return cls(
            job_id=require_str(d.get("job_id"), "JobResult.job_id"),
            status="Finished",
            output_dir=require_str(d.get("output_dir"), "JobResult.output_dir"),
            manifest_path=require_str(d.get("manifest_path"), "JobResult.manifest_path"),
            resolved_device=require_str(d.get("resolved_device"), "JobResult.resolved_device"),
            resolved_options=MappingProxyType(require_dict(d.get("resolved_options", {}), "JobResult.resolved_options")),
            source_sample_rate=require_int(d.get("source_sample_rate"), "JobResult.source_sample_rate"),
            processing_sample_rate=require_int(d.get("processing_sample_rate"), "JobResult.processing_sample_rate"),
            export_sample_rate=require_int(d.get("export_sample_rate"), "JobResult.export_sample_rate"),
            attenuation_factor=require_float(d.get("attenuation_factor"), "JobResult.attenuation_factor"),
            skipped_existing=require_bool(d.get("skipped_existing"), "JobResult.skipped_existing"),
            reused_from_job_id=reused,
            created_files=tuple(ExportedFileInfo.from_dict(x) for x in cast(list[object], created_raw)),
            existing_files=tuple(ExportedFileInfo.from_dict(x) for x in cast(list[object], existing_raw)),
            warnings=tuple(require_str(w, "JobResult.warnings[]", non_empty=False) for w in cast(list[object], warnings_raw)),
            telemetry=None if d.get("telemetry") is None else RuntimeTelemetry.from_dict(d.get("telemetry")),
        )


@dataclass(frozen=True, slots=True)
class PublishManifest:
    schema_version: int
    job_id: str
    committed_at: str
    request_digest: str
    result_compat_digest: str
    spec_digest: str
    model_id: str
    revision: str
    resolved_device: str
    resolved_options: Mapping[str, int | float | bool | str | None]
    input_fingerprint: InputFingerprint
    source_sample_rate: int
    processing_sample_rate: int
    export_sample_rate: int
    attenuation_factor: float
    created_files: tuple[ExportedFileInfo, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError(
                "UNSUPPORTED_SCHEMA_VERSION",
                f"Unsupported PublishManifest schema_version={self.schema_version}",
            )
        if not _UUID_OR_ID_RE.fullmatch(self.job_id):
            raise ContractValidationError("INVALID_IDENTIFIER", f"Invalid PublishManifest.job_id: {self.job_id!r}")
        if not self.committed_at.strip():
            raise ContractValidationError("INVALID_VALUE", "PublishManifest.committed_at must not be empty")
        for digest_name, digest_val in (
            ("request_digest", self.request_digest),
            ("result_compat_digest", self.result_compat_digest),
            ("spec_digest", self.spec_digest),
        ):
            if not _SHA256_RE.fullmatch(digest_val):
                raise ContractValidationError("INVALID_VALUE", f"PublishManifest.{digest_name} must be 64 hex chars")
        _ = validate_model_id(self.model_id)
        _ = validate_safe_path_token(self.revision, "PublishManifest.revision")
        if not self.resolved_device.strip():
            raise ContractValidationError("INVALID_VALUE", "PublishManifest.resolved_device must not be empty")
        if self.source_sample_rate <= 0 or self.processing_sample_rate <= 0 or self.export_sample_rate <= 0:
            raise ContractValidationError("INVALID_VALUE", "Sample rates in PublishManifest must be > 0")
        if not math.isfinite(self.attenuation_factor) or self.attenuation_factor <= 0.0:
            raise ContractValidationError("INVALID_VALUE", "PublishManifest.attenuation_factor must be finite and > 0")
        if not self.created_files:
            raise ContractValidationError("INVALID_VALUE", "PublishManifest.created_files must not be empty")
        manifest_stems_ci = [f.stem.casefold() for f in self.created_files]
        if len(set(manifest_stems_ci)) != len(manifest_stems_ci):
            raise ContractValidationError(
                "INVALID_VALUE", "Duplicate stem (case-insensitive on Windows) in PublishManifest.created_files"
            )
        manifest_paths_ci = [Path(f.path).as_posix().casefold() for f in self.created_files]
        if len(set(manifest_paths_ci)) != len(manifest_paths_ci):
            raise ContractValidationError(
                "INVALID_VALUE", "Duplicate output path (case-insensitive on Windows) in PublishManifest.created_files"
            )
        object.__setattr__(
            self,
            "resolved_options",
            _freeze_scalar_options(self.resolved_options, "PublishManifest.resolved_options"),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "committed_at": self.committed_at,
            "request_digest": self.request_digest,
            "result_compat_digest": self.result_compat_digest,
            "spec_digest": self.spec_digest,
            "model_id": self.model_id,
            "revision": self.revision,
            "resolved_device": self.resolved_device,
            "resolved_options": dict(self.resolved_options),
            "input_fingerprint": self.input_fingerprint.to_dict(),
            "source_sample_rate": self.source_sample_rate,
            "processing_sample_rate": self.processing_sample_rate,
            "export_sample_rate": self.export_sample_rate,
            "attenuation_factor": self.attenuation_factor,
            "created_files": [f.to_dict() for f in self.created_files],
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, raw: object) -> PublishManifest:
        d = require_dict(raw, "PublishManifest")
        reject_unknown_keys(
            d,
            frozenset(
                {
                    "schema_version",
                    "job_id",
                    "committed_at",
                    "request_digest",
                    "result_compat_digest",
                    "spec_digest",
                    "model_id",
                    "revision",
                    "resolved_device",
                    "resolved_options",
                    "input_fingerprint",
                    "source_sample_rate",
                    "processing_sample_rate",
                    "export_sample_rate",
                    "attenuation_factor",
                    "created_files",
                    "warnings",
                }
            ),
            "PublishManifest",
        )
        sv = require_int(d.get("schema_version"), "PublishManifest.schema_version")
        if sv != SCHEMA_VERSION:
            raise ContractValidationError("UNSUPPORTED_SCHEMA_VERSION", f"Unsupported manifest schema_version={sv}")
        created_raw = d.get("created_files", [])
        warnings_raw = d.get("warnings", [])
        if not isinstance(created_raw, list) or not isinstance(warnings_raw, list):
            raise ContractValidationError("INVALID_TYPE", "created_files and warnings must be lists")
        return cls(
            schema_version=sv,
            job_id=require_str(d.get("job_id"), "PublishManifest.job_id"),
            committed_at=require_str(d.get("committed_at"), "PublishManifest.committed_at"),
            request_digest=require_str(d.get("request_digest"), "PublishManifest.request_digest"),
            result_compat_digest=require_str(d.get("result_compat_digest"), "PublishManifest.result_compat_digest"),
            spec_digest=require_str(d.get("spec_digest"), "PublishManifest.spec_digest"),
            model_id=require_str(d.get("model_id"), "PublishManifest.model_id"),
            revision=require_str(d.get("revision"), "PublishManifest.revision"),
            resolved_device=require_str(d.get("resolved_device"), "PublishManifest.resolved_device"),
            resolved_options=_freeze_scalar_options(
                require_dict(d.get("resolved_options", {}), "PublishManifest.resolved_options"),
                "PublishManifest.resolved_options",
            ),
            input_fingerprint=InputFingerprint.from_dict(d.get("input_fingerprint")),
            source_sample_rate=require_int(d.get("source_sample_rate"), "PublishManifest.source_sample_rate"),
            processing_sample_rate=require_int(d.get("processing_sample_rate"), "PublishManifest.processing_sample_rate"),
            export_sample_rate=require_int(d.get("export_sample_rate"), "PublishManifest.export_sample_rate"),
            attenuation_factor=require_float(d.get("attenuation_factor"), "PublishManifest.attenuation_factor"),
            created_files=tuple(ExportedFileInfo.from_dict(x) for x in cast(list[object], created_raw)),
            warnings=tuple(require_str(w, "PublishManifest.warnings[]", non_empty=False) for w in cast(list[object], warnings_raw)),
        )


@dataclass(frozen=True, slots=True)
class SessionKey:
    model_id: str
    revision: str
    spec_digest: str
    backend_id: str
    resolved_device: str
    vram_limit_gb: float
    load_options_hash: str

    def __post_init__(self) -> None:
        if not math.isfinite(self.vram_limit_gb) or self.vram_limit_gb < 0.0:
            raise ContractValidationError("INVALID_VALUE", "SessionKey.vram_limit_gb must be finite and >= 0")

    @classmethod
    def build(
        cls,
        *,
        spec: ModelSpec,
        spec_digest: str,
        resolved_device: str,
        vram_limit_gb: float,
        load_options: Mapping[str, object],
    ) -> SessionKey:
        return cls(
            model_id=spec.id,
            revision=spec.revision,
            spec_digest=spec_digest,
            backend_id=spec.backend_id,
            resolved_device=resolved_device,
            vram_limit_gb=float(vram_limit_gb),
            load_options_hash=sha256_canonical_json(dict(load_options)),
        )


@dataclass(frozen=True, slots=True)
class ErrorDetail:
    code: str
    message: str
    recoverable: bool = True

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "message": self.message, "recoverable": self.recoverable}

    @classmethod
    def from_dict(cls, raw: object) -> ErrorDetail:
        d = require_dict(raw, "ErrorDetail")
        reject_unknown_keys(d, frozenset({"code", "message", "recoverable"}), "ErrorDetail")
        return cls(
            code=require_str(d.get("code"), "ErrorDetail.code"),
            message=require_str(d.get("message"), "ErrorDetail.message"),
            recoverable=require_bool(d.get("recoverable", True), "ErrorDetail.recoverable"),
        )


@dataclass(frozen=True, slots=True)
class ReadyEventPayload:
    available_backends: tuple[str, ...]
    unavailable_backends: Mapping[str, str]

    def __post_init__(self) -> None:
        if len(set(self.available_backends)) != len(self.available_backends):
            raise ContractValidationError("INVALID_VALUE", "available_backends must not contain duplicates")
        clean_unavail = {
            require_str(k, "unavailable_backends key"): require_str(v, f"unavailable_backends[{k}]", non_empty=False)
            for k, v in self.unavailable_backends.items()
        }
        object.__setattr__(self, "unavailable_backends", MappingProxyType(clean_unavail))
        overlap = set(self.available_backends) & set(clean_unavail.keys())
        if overlap:
            raise ContractValidationError(
                "INVALID_VALUE",
                f"Backend(s) cannot be both available and unavailable: {sorted(overlap)}",
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "available_backends": list(self.available_backends),
            "unavailable_backends": dict(self.unavailable_backends),
        }

    @classmethod
    def from_dict(cls, raw: object) -> ReadyEventPayload:
        d = require_dict(raw, "ReadyEventPayload")
        reject_unknown_keys(d, frozenset({"available_backends", "unavailable_backends"}), "ReadyEventPayload")
        avail_raw = d.get("available_backends", [])
        if not isinstance(avail_raw, list):
            raise ContractValidationError("INVALID_TYPE", "available_backends must be a list")
        unavail_raw = require_dict(d.get("unavailable_backends", {}), "unavailable_backends")
        unavail = {k: require_str(v, f"unavailable_backends[{k}]", non_empty=False) for k, v in unavail_raw.items()}
        return cls(
            available_backends=tuple(require_str(x, "available_backends[]") for x in cast(list[object], avail_raw)),
            unavailable_backends=MappingProxyType(unavail),
        )


V1_IPC_COMMANDS: frozenset[str] = frozenset({"load", "infer", "cancel", "exit"})
V1_IPC_EVENTS: frozenset[str] = frozenset(
    {"ready", "stage", "progress", "progress_text", "model_loading", "model_loaded", "infer_start", "infer_done"}
)
V1_IPC_STAGES: frozenset[str] = frozenset(
    {"preparing", "downloading", "loading", "resampling", "separating", "exporting"}
)


@dataclass(frozen=True, slots=True)
class ProgressEventPayload:
    stage: str
    progress: float
    text: str = ""

    def __post_init__(self) -> None:
        if self.stage not in V1_IPC_STAGES:
            raise ContractValidationError("INVALID_VALUE", f"Invalid IPC stage: {self.stage!r}")
        if not math.isfinite(self.progress) or not (0.0 <= self.progress <= 1.0):
            raise ContractValidationError("INVALID_VALUE", "ProgressEventPayload.progress must be in [0.0, 1.0]")

    def to_dict(self) -> dict[str, object]:
        return {"stage": self.stage, "progress": self.progress, "text": self.text}

    @classmethod
    def from_dict(cls, raw: object) -> ProgressEventPayload:
        d = require_dict(raw, "ProgressEventPayload")
        reject_unknown_keys(d, frozenset({"stage", "progress", "text"}), "ProgressEventPayload")
        return cls(
            stage=require_str(d.get("stage"), "ProgressEventPayload.stage"),
            progress=require_float(d.get("progress"), "ProgressEventPayload.progress"),
            text=require_str(d.get("text", ""), "ProgressEventPayload.text", non_empty=False),
        )


@dataclass(frozen=True, slots=True)
class StageEventPayload:
    stage: str
    detail: str = ""

    def __post_init__(self) -> None:
        if self.stage not in V1_IPC_STAGES:
            raise ContractValidationError("INVALID_VALUE", f"Invalid IPC stage: {self.stage!r}")

    def to_dict(self) -> dict[str, object]:
        return {"stage": self.stage, "detail": self.detail}

    @classmethod
    def from_dict(cls, raw: object) -> StageEventPayload:
        d = require_dict(raw, "StageEventPayload")
        reject_unknown_keys(d, frozenset({"stage", "detail"}), "StageEventPayload")
        return cls(
            stage=require_str(d.get("stage"), "StageEventPayload.stage"),
            detail=require_str(d.get("detail", ""), "StageEventPayload.detail", non_empty=False),
        )


@dataclass(frozen=True, slots=True)
class ModelLoadingEventPayload:
    model_id: str
    revision: str
    backend_id: str

    def __post_init__(self) -> None:
        _ = validate_model_id(self.model_id)
        _ = validate_safe_path_token(self.revision, "ModelLoadingEventPayload.revision")
        if not self.backend_id.strip():
            raise ContractValidationError("INVALID_VALUE", "ModelLoadingEventPayload.backend_id must not be empty")

    def to_dict(self) -> dict[str, object]:
        return {"model_id": self.model_id, "revision": self.revision, "backend_id": self.backend_id}

    @classmethod
    def from_dict(cls, raw: object) -> ModelLoadingEventPayload:
        d = require_dict(raw, "ModelLoadingEventPayload")
        reject_unknown_keys(d, frozenset({"model_id", "revision", "backend_id"}), "ModelLoadingEventPayload")
        return cls(
            model_id=require_str(d.get("model_id"), "ModelLoadingEventPayload.model_id"),
            revision=require_str(d.get("revision"), "ModelLoadingEventPayload.revision"),
            backend_id=require_str(d.get("backend_id"), "ModelLoadingEventPayload.backend_id"),
        )


@dataclass(frozen=True, slots=True)
class ModelLoadedEventPayload:
    model_id: str
    revision: str
    backend_id: str
    resolved_device: str
    cache_hit: bool = False

    def __post_init__(self) -> None:
        _ = validate_model_id(self.model_id)
        _ = validate_safe_path_token(self.revision, "ModelLoadedEventPayload.revision")
        if not self.backend_id.strip() or not self.resolved_device.strip():
            raise ContractValidationError("INVALID_VALUE", "backend_id and resolved_device must not be empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "backend_id": self.backend_id,
            "resolved_device": self.resolved_device,
            "cache_hit": self.cache_hit,
        }

    @classmethod
    def from_dict(cls, raw: object) -> ModelLoadedEventPayload:
        d = require_dict(raw, "ModelLoadedEventPayload")
        reject_unknown_keys(
            d,
            frozenset({"model_id", "revision", "backend_id", "resolved_device", "cache_hit"}),
            "ModelLoadedEventPayload",
        )
        return cls(
            model_id=require_str(d.get("model_id"), "ModelLoadedEventPayload.model_id"),
            revision=require_str(d.get("revision"), "ModelLoadedEventPayload.revision"),
            backend_id=require_str(d.get("backend_id"), "ModelLoadedEventPayload.backend_id"),
            resolved_device=require_str(d.get("resolved_device"), "ModelLoadedEventPayload.resolved_device"),
            cache_hit=require_bool(d.get("cache_hit", False), "ModelLoadedEventPayload.cache_hit"),
        )


@dataclass(frozen=True, slots=True)
class InferStartEventPayload:
    input_file: str
    model_id: str

    def __post_init__(self) -> None:
        if not self.input_file.strip():
            raise ContractValidationError("INVALID_VALUE", "InferStartEventPayload.input_file must not be empty")
        _ = validate_model_id(self.model_id)

    def to_dict(self) -> dict[str, object]:
        return {"input_file": self.input_file, "model_id": self.model_id}

    @classmethod
    def from_dict(cls, raw: object) -> InferStartEventPayload:
        d = require_dict(raw, "InferStartEventPayload")
        reject_unknown_keys(d, frozenset({"input_file", "model_id"}), "InferStartEventPayload")
        return cls(
            input_file=require_str(d.get("input_file"), "InferStartEventPayload.input_file"),
            model_id=require_str(d.get("model_id"), "InferStartEventPayload.model_id"),
        )


@dataclass(frozen=True, slots=True)
class InferDoneEventPayload:
    input_file: str
    status: Literal["success", "error", "cancelled"]

    def __post_init__(self) -> None:
        if not self.input_file.strip():
            raise ContractValidationError("INVALID_VALUE", "InferDoneEventPayload.input_file must not be empty")
        if self.status not in ("success", "error", "cancelled"):
            raise ContractValidationError("INVALID_VALUE", f"Invalid InferDoneEventPayload.status: {self.status!r}")

    def to_dict(self) -> dict[str, object]:
        return {"input_file": self.input_file, "status": self.status}

    @classmethod
    def from_dict(cls, raw: object) -> InferDoneEventPayload:
        d = require_dict(raw, "InferDoneEventPayload")
        reject_unknown_keys(d, frozenset({"input_file", "status"}), "InferDoneEventPayload")
        st = require_str(d.get("status"), "InferDoneEventPayload.status")
        if st == "success":
            st_lit: Literal["success", "error", "cancelled"] = "success"
        elif st == "error":
            st_lit = "error"
        elif st == "cancelled":
            st_lit = "cancelled"
        else:
            raise ContractValidationError("INVALID_VALUE", f"Invalid InferDoneEventPayload.status: {st!r}")
        return cls(
            input_file=require_str(d.get("input_file"), "InferDoneEventPayload.input_file"),
            status=st_lit,
        )


@dataclass(frozen=True, slots=True)
class LoadResponseData:
    model_id: str
    revision: str
    backend_id: str
    resolved_device: str
    backend_runtime_version: str
    cache_hit: bool
    telemetry: RuntimeTelemetry | None = None

    def __post_init__(self) -> None:
        _ = validate_model_id(self.model_id)
        _ = validate_safe_path_token(self.revision, "LoadResponseData.revision")
        if not self.backend_id.strip() or not self.resolved_device.strip() or not self.backend_runtime_version.strip():
            raise ContractValidationError("INVALID_VALUE", "LoadResponseData fields must not be empty")

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "model_id": self.model_id,
            "revision": self.revision,
            "backend_id": self.backend_id,
            "resolved_device": self.resolved_device,
            "backend_runtime_version": self.backend_runtime_version,
            "cache_hit": self.cache_hit,
        }
        if self.telemetry is not None:
            out["telemetry"] = self.telemetry.to_dict()
        return out

    @classmethod
    def from_dict(cls, raw: object) -> LoadResponseData:
        d = require_dict(raw, "LoadResponseData")
        reject_unknown_keys(
            d,
            frozenset(
                {"model_id", "revision", "backend_id", "resolved_device", "backend_runtime_version", "cache_hit", "telemetry"}
            ),
            "LoadResponseData",
        )
        return cls(
            model_id=require_str(d.get("model_id"), "LoadResponseData.model_id"),
            revision=require_str(d.get("revision"), "LoadResponseData.revision"),
            backend_id=require_str(d.get("backend_id"), "LoadResponseData.backend_id"),
            resolved_device=require_str(d.get("resolved_device"), "LoadResponseData.resolved_device"),
            backend_runtime_version=require_str(d.get("backend_runtime_version"), "LoadResponseData.backend_runtime_version"),
            cache_hit=require_bool(d.get("cache_hit"), "LoadResponseData.cache_hit"),
            telemetry=None if d.get("telemetry") is None else RuntimeTelemetry.from_dict(d.get("telemetry")),
        )


@dataclass(frozen=True, slots=True)
class LoadCommandPayload:
    model_spec: ModelSpec
    device_policy: DevicePolicy
    artifact_policy: ArtifactPolicy
    load_options: Mapping[str, int | float | bool | str | None] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        validated = validate_load_options(self.model_spec, self.load_options)
        object.__setattr__(self, "load_options", validated)

    def to_dict(self) -> dict[str, object]:
        return {
            "model_spec": self.model_spec.to_dict(),
            "device_policy": self.device_policy.to_dict(),
            "artifact_policy": self.artifact_policy.to_dict(),
            "load_options": dict(self.load_options),
        }

    @classmethod
    def from_dict(cls, raw: object) -> LoadCommandPayload:
        d = require_dict(raw, "LoadCommandPayload")
        reject_unknown_keys(d, frozenset({"model_spec", "device_policy", "artifact_policy", "load_options"}), "LoadCommandPayload")
        spec = ModelSpec.from_dict(d.get("model_spec"))
        raw_opts = require_dict(d.get("load_options", {}), "LoadCommandPayload.load_options")
        validated = validate_load_options(spec, raw_opts)
        return cls(
            model_spec=spec,
            device_policy=DevicePolicy.from_dict(d.get("device_policy")),
            artifact_policy=ArtifactPolicy.from_dict(d.get("artifact_policy")),
            load_options=validated,
        )


_COMMAND_ENVELOPE_KEYS: frozenset[str] = frozenset(
    {"protocol_version", "req_id", "generation_id", "command", "job_id", "snapshot", "payload"}
)
_EVENT_ENVELOPE_KEYS: frozenset[str] = frozenset(
    {"protocol_version", "req_id", "generation_id", "event", "job_id", "payload"}
)
_RESPONSE_ENVELOPE_KEYS: frozenset[str] = frozenset(
    {"protocol_version", "req_id", "generation_id", "response_for", "status", "job_id", "data", "error"}
)


def _validate_ipc_command(d: dict[str, object], job_id: object) -> None:
    reject_unknown_keys(d, _COMMAND_ENVELOPE_KEYS, "IPCCommand")
    cmd = require_str(d.get("command"), "IPCEnvelope.command")
    if cmd not in V1_IPC_COMMANDS:
        raise ContractValidationError("UNKNOWN_IPC_COMMAND", f"Unknown IPC command: {cmd!r}")

    if cmd == "infer":
        if job_id is None or not _UUID_OR_ID_RE.fullmatch(str(job_id)):
            raise ContractValidationError("INVALID_ENVELOPE", "Command 'infer' requires valid non-null job_id")
        if "snapshot" not in d or d.get("snapshot") is None:
            raise ContractValidationError("MISSING_FIELD", "Command 'infer' requires 'snapshot'")
        if d.get("payload") is not None:
            raise ContractValidationError("INVALID_ENVELOPE", "Command 'infer' must not carry 'payload'")
        snap = JobRequestSnapshot.from_dict(d.get("snapshot"))
        if snap.job_id != job_id:
            raise ContractValidationError(
                "INVALID_ENVELOPE",
                f"Command 'infer' job_id ({job_id!r}) != snapshot.job_id ({snap.job_id!r})",
            )
    elif cmd == "load":
        if d.get("snapshot") is not None:
            raise ContractValidationError("INVALID_ENVELOPE", "Command 'load' must not carry 'snapshot'")
        _ = LoadCommandPayload.from_dict(d.get("payload"))
    elif cmd == "cancel":
        if job_id is None or not _UUID_OR_ID_RE.fullmatch(str(job_id)):
            raise ContractValidationError("INVALID_ENVELOPE", "Command 'cancel' requires valid non-null job_id")
        if d.get("snapshot") is not None or d.get("payload") is not None:
            raise ContractValidationError("INVALID_ENVELOPE", "Command 'cancel' must not carry snapshot or payload")
    elif cmd == "exit":
        if job_id is not None or d.get("snapshot") is not None or d.get("payload") is not None:
            raise ContractValidationError("INVALID_ENVELOPE", "Command 'exit' must not carry job_id, snapshot, or payload")


def _validate_ipc_event(d: dict[str, object], req_id: object, job_id: object) -> None:
    reject_unknown_keys(d, _EVENT_ENVELOPE_KEYS, "IPCEvent")
    ev = require_str(d.get("event"), "IPCEnvelope.event")
    if ev not in V1_IPC_EVENTS:
        raise ContractValidationError("UNKNOWN_IPC_EVENT", f"Unknown IPC event: {ev!r}")

    if ev == "ready":
        if req_id is not None or job_id is not None:
            raise ContractValidationError("INVALID_ENVELOPE", "Event 'ready' must have req_id=None and job_id=None")
        _ = ReadyEventPayload.from_dict(d.get("payload"))
        return

    if req_id is None:
        raise ContractValidationError("MISSING_FIELD", f"Event {ev!r} requires non-null req_id")

    if ev in ("stage", "progress", "progress_text", "infer_start", "infer_done") and (
        job_id is None or not _UUID_OR_ID_RE.fullmatch(str(job_id))
    ):
        raise ContractValidationError("INVALID_ENVELOPE", f"Event {ev!r} requires valid non-null job_id")

    if ev == "progress":
        _ = ProgressEventPayload.from_dict(d.get("payload"))
    elif ev == "progress_text":
        pl = require_dict(d.get("payload"), "ProgressTextPayload")
        reject_unknown_keys(pl, frozenset({"text"}), "ProgressTextPayload")
        _ = require_str(pl.get("text"), "ProgressTextPayload.text", non_empty=False)
    elif ev == "stage":
        _ = StageEventPayload.from_dict(d.get("payload"))
    elif ev == "model_loading":
        _ = ModelLoadingEventPayload.from_dict(d.get("payload"))
    elif ev == "model_loaded":
        _ = ModelLoadedEventPayload.from_dict(d.get("payload"))
    elif ev == "infer_start":
        _ = InferStartEventPayload.from_dict(d.get("payload"))
    elif ev == "infer_done":
        _ = InferDoneEventPayload.from_dict(d.get("payload"))


def validate_ipc_envelope(raw: object, *, expected_command: str | None = None) -> dict[str, object]:
    """Validates IPC envelope structure and command/event/response message contracts."""
    d = require_dict(raw, "IPCEnvelope")
    pv = require_int(d.get("protocol_version"), "IPCEnvelope.protocol_version")
    if pv != PROTOCOL_VERSION:
        raise ContractValidationError(
            "UNSUPPORTED_PROTOCOL_VERSION",
            f"Unsupported protocol_version={pv}, expected {PROTOCOL_VERSION}",
        )
    gen_id = require_int(d.get("generation_id"), "IPCEnvelope.generation_id")
    if gen_id < 0:
        raise ContractValidationError("INVALID_VALUE", "IPCEnvelope.generation_id must be >= 0")

    req_id = d.get("req_id")
    if req_id is not None:
        _ = require_str(req_id, "IPCEnvelope.req_id")

    job_id = d.get("job_id")
    if job_id is not None:
        _ = require_str(job_id, "IPCEnvelope.job_id")

    if "command" in d:
        if req_id is None:
            raise ContractValidationError("MISSING_FIELD", "Command envelope requires non-null req_id")
        _validate_ipc_command(d, job_id)
    elif "event" in d:
        _validate_ipc_event(d, req_id, job_id)
    elif "status" in d:
        reject_unknown_keys(d, _RESPONSE_ENVELOPE_KEYS, "IPCResponse")
        status = require_str(d.get("status"), "IPCEnvelope.status")
        if status not in ("success", "error", "worker_stopped"):
            raise ContractValidationError("INVALID_VALUE", f"Invalid response status: {status!r}")
        if req_id is None:
            raise ContractValidationError("MISSING_FIELD", "Response envelope requires non-null req_id")

        response_for_raw = d.get("response_for")
        if response_for_raw is None:
            if expected_command is None:
                raise ContractValidationError("MISSING_FIELD", "Response envelope requires 'response_for' command discriminator")
            response_for = expected_command
        else:
            response_for = require_str(response_for_raw, "IPCEnvelope.response_for")
            if expected_command is not None and response_for != expected_command:
                raise ContractValidationError(
                    "INVALID_ENVELOPE",
                    f"Response 'response_for' ({response_for!r}) != expected command ({expected_command!r})",
                )
        if response_for not in V1_IPC_COMMANDS:
            raise ContractValidationError("UNKNOWN_IPC_COMMAND", f"Unknown response_for command: {response_for!r}")

        if status == "error":
            _ = ErrorDetail.from_dict(d.get("error"))
            if d.get("data") is not None:
                raise ContractValidationError("INVALID_ENVELOPE", "Error response must not contain non-null 'data'")
        elif status == "worker_stopped":
            if d.get("data") is not None:
                raise ContractValidationError("INVALID_ENVELOPE", "worker_stopped response must not contain non-null 'data'")
        elif status == "success":
            if d.get("error") is not None:
                raise ContractValidationError("INVALID_ENVELOPE", "Success response must not contain non-null 'error'")
            data = d.get("data")
            if response_for == "infer":
                if job_id is None or not _UUID_OR_ID_RE.fullmatch(str(job_id)):
                    raise ContractValidationError("INVALID_ENVELOPE", "Infer response requires valid non-null job_id")
                res = JobResult.from_dict(data)
                if res.job_id != job_id:
                    raise ContractValidationError(
                        "INVALID_ENVELOPE",
                        f"Response job_id ({job_id!r}) != JobResult.job_id ({res.job_id!r})",
                    )
            elif response_for == "load":
                _ = LoadResponseData.from_dict(data)
            elif response_for in ("cancel", "exit") and data is not None:
                raise ContractValidationError(
                    "INVALID_ENVELOPE",
                    f"Success response for {response_for!r} must have data=None",
                )
    else:
        raise ContractValidationError("INVALID_ENVELOPE", "IPC message must contain 'command', 'event', or 'status'")

    return d
