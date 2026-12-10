"""Contracts, builtin preset loader, and static validation for multi-step AI Audio Lab chains."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

from app.audio_lab.contracts import DspStepSpec
from app.core.logging import get_logger
from app.core.validation import (
    ContractValidationError,
    reject_unknown_keys,
    require_bool,
    require_dict,
    require_int,
    require_str,
)
from app.inference.contracts import (
    AudioExportFormat,
    ClippingPolicy,
    DevicePolicy,
    SampleRateMode,
)
from app.inference.options import validate_model_options

if TYPE_CHECKING:
    from app.models.manager import ModelManager

logger = get_logger(__name__)

CHAIN_SCHEMA_VERSION = 1
_BUILTIN_CHAINS_PATH = Path(__file__).resolve().parent.parent / "models" / "catalog" / "chains.json"


@dataclass(frozen=True, slots=True)
class SeparateStep:
    """AI separation/restoration step whose selected stem/derived output feeds the next step."""

    step_id: str
    model_id: str
    stem_selector: str
    raw_options: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))
    device_policy: DevicePolicy | None = None

    def __post_init__(self) -> None:
        sid = self.step_id.strip()
        mid = self.model_id.strip()
        sel = self.stem_selector.strip()
        if not sid or not mid or not sel:
            raise ContractValidationError(
                "INVALID_VALUE", "SeparateStep requires non-empty step_id, model_id, and stem_selector"
            )
        object.__setattr__(self, "step_id", sid)
        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "stem_selector", sel)
        object.__setattr__(self, "raw_options", MappingProxyType(dict(self.raw_options)))

    def to_dict(self) -> dict[str, object]:
        d: dict[str, object] = {
            "kind": "separate",
            "step_id": self.step_id,
            "model_id": self.model_id,
            "stem_selector": self.stem_selector,
        }
        if self.raw_options:
            d["raw_options"] = dict(self.raw_options)
        if self.device_policy is not None:
            d["device_policy"] = self.device_policy.to_dict()
        return d

    @classmethod
    def from_dict(cls, raw: object) -> SeparateStep:
        d = require_dict(raw, "SeparateStep")
        reject_unknown_keys(
            d,
            frozenset({"kind", "step_id", "model_id", "stem_selector", "raw_options", "device_policy"}),
            "SeparateStep",
        )
        opts_raw = d.get("raw_options", {})
        if not isinstance(opts_raw, Mapping):
            raise ContractValidationError("INVALID_TYPE", "SeparateStep.raw_options must be a mapping")
        dev_raw = d.get("device_policy")
        dev = DevicePolicy.from_dict(dev_raw) if dev_raw is not None else None
        return cls(
            step_id=require_str(d.get("step_id"), "SeparateStep.step_id"),
            model_id=require_str(d.get("model_id"), "SeparateStep.model_id"),
            stem_selector=require_str(d.get("stem_selector"), "SeparateStep.stem_selector"),
            raw_options=dict(cast(Mapping[str, object], opts_raw)),
            device_policy=dev,
        )


@dataclass(frozen=True, slots=True)
class DspStep:
    """CPU DSP processing step inside an AI Audio Lab chain."""

    step_id: str
    dsp: DspStepSpec

    def __post_init__(self) -> None:
        sid = self.step_id.strip()
        if not sid:
            raise ContractValidationError("INVALID_VALUE", "DspStep.step_id must be non-empty")
        object.__setattr__(self, "step_id", sid)

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "dsp",
            "step_id": self.step_id,
            "dsp": self.dsp.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: object) -> DspStep:
        d = require_dict(raw, "DspStep")
        reject_unknown_keys(d, frozenset({"kind", "step_id", "dsp"}), "DspStep")
        return cls(
            step_id=require_str(d.get("step_id"), "DspStep.step_id"),
            dsp=DspStepSpec.from_dict(d.get("dsp")),
        )


type ChainStep = SeparateStep | DspStep


def _step_from_dict(raw: object) -> ChainStep:
    d = require_dict(raw, "ChainStep")
    kind = require_str(d.get("kind"), "ChainStep.kind")
    if kind == "separate":
        return SeparateStep.from_dict(d)
    if kind == "dsp":
        return DspStep.from_dict(d)
    raise ContractValidationError("INVALID_VALUE", f"Unsupported chain step kind: {kind!r}")


@dataclass(frozen=True, slots=True)
class ChainSpec:
    """Versioned definition of a sequential AI + DSP audio processing workflow."""

    id: str
    name: str
    steps: tuple[ChainStep, ...]
    schema_version: int = CHAIN_SCHEMA_VERSION
    description: str = ""
    keep_intermediate: bool = False
    batch_by_stage: bool = True
    export_format: AudioExportFormat = AudioExportFormat.WAV_24
    clipping_policy: ClippingPolicy = ClippingPolicy.LINEAR_ATTENUATE
    sample_rate_mode: SampleRateMode = SampleRateMode.SOURCE
    builtin: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != CHAIN_SCHEMA_VERSION:
            raise ContractValidationError(
                "UNSUPPORTED_SCHEMA_VERSION",
                f"Unsupported ChainSpec schema_version={self.schema_version}",
            )
        cid = self.id.strip()
        cname = self.name.strip()
        if not cid or not cname:
            raise ContractValidationError("INVALID_VALUE", "ChainSpec id and name must be non-empty")
        if not self.steps:
            raise ContractValidationError("INVALID_VALUE", "ChainSpec must contain at least one step")
        seen_ids: set[str] = set()
        for step in self.steps:
            if step.step_id in seen_ids:
                raise ContractValidationError("DUPLICATE_STEP_ID", f"Duplicate step_id: {step.step_id!r}")
            seen_ids.add(step.step_id)
        object.__setattr__(self, "id", cid)
        object.__setattr__(self, "name", cname)
        object.__setattr__(self, "steps", tuple(self.steps))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "keep_intermediate": bool(self.keep_intermediate),
            "batch_by_stage": bool(self.batch_by_stage),
            "export_format": self.export_format.value,
            "clipping_policy": self.clipping_policy.value,
            "sample_rate_mode": self.sample_rate_mode.value,
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, raw: object, *, builtin: bool = False) -> ChainSpec:
        d = require_dict(raw, "ChainSpec")
        reject_unknown_keys(
            d,
            frozenset(
                {
                    "schema_version",
                    "id",
                    "name",
                    "description",
                    "keep_intermediate",
                    "batch_by_stage",
                    "export_format",
                    "clipping_policy",
                    "sample_rate_mode",
                    "steps",
                }
            ),
            "ChainSpec",
        )
        steps_raw = d.get("steps")
        if not isinstance(steps_raw, list):
            raise ContractValidationError("INVALID_TYPE", "ChainSpec.steps must be a list")
        steps = tuple(_step_from_dict(item) for item in cast(list[object], steps_raw))
        fmt_raw = require_str(d.get("export_format", AudioExportFormat.WAV_24.value), "ChainSpec.export_format")
        clip_raw = require_str(
            d.get("clipping_policy", ClippingPolicy.LINEAR_ATTENUATE.value), "ChainSpec.clipping_policy"
        )
        sr_raw = require_str(d.get("sample_rate_mode", SampleRateMode.SOURCE.value), "ChainSpec.sample_rate_mode")
        return cls(
            schema_version=require_int(d.get("schema_version", CHAIN_SCHEMA_VERSION), "ChainSpec.schema_version"),
            id=require_str(d.get("id"), "ChainSpec.id"),
            name=require_str(d.get("name"), "ChainSpec.name"),
            description=str(d.get("description", "")),
            steps=steps,
            keep_intermediate=require_bool(d.get("keep_intermediate", False), "ChainSpec.keep_intermediate"),
            batch_by_stage=require_bool(d.get("batch_by_stage", True), "ChainSpec.batch_by_stage"),
            export_format=AudioExportFormat(fmt_raw),
            clipping_policy=ClippingPolicy(clip_raw),
            sample_rate_mode=SampleRateMode(sr_raw),
            builtin=builtin,
        )


@dataclass(frozen=True, slots=True)
class StepValidationStatus:
    """Per-step resolution and dependency readiness for UI feedback and preflight."""

    step_id: str
    status: str  # "ready" | "missing" | "invalid"
    display_target: str
    error: str = ""
    resolved_model_id: str = ""


@dataclass(frozen=True, slots=True)
class ChainValidationReport:
    """Static preflight validation summary before executing a ChainSpec."""

    valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    missing_model_ids: tuple[str, ...]


def inspect_chain_steps(
    steps: tuple[ChainStep, ...] | list[ChainStep],
    model_manager: ModelManager,
) -> tuple[list[StepValidationStatus], list[str], list[str]]:
    """Inspects steps without mutating catalog state; returns (statuses, errors, missing_model_ids)."""
    statuses: list[StepValidationStatus] = []
    errors: list[str] = []
    missing_ids: list[str] = []

    for step in steps:
        if isinstance(step, DspStep):
            statuses.append(
                StepValidationStatus(
                    step_id=step.step_id,
                    status="ready",
                    display_target=step.dsp.operation,
                )
            )
            continue

        spec = model_manager.get_model_spec(step.model_id)
        if spec is None:
            msg = f"Step '{step.step_id}': unknown model_id '{step.model_id}'"
            errors.append(msg)
            statuses.append(
                StepValidationStatus(
                    step_id=step.step_id,
                    status="invalid",
                    display_target=step.model_id,
                    error=msg,
                )
            )
            continue

        step_errors: list[str] = []
        available_outputs = set(spec.stems) | {d.name for d in spec.derived_outputs}
        if step.stem_selector not in available_outputs:
            msg = (
                f"Step '{step.step_id}': stem '{step.stem_selector}' is not produced by '{spec.name}' "
                f"(available: {', '.join(sorted(available_outputs))})"
            )
            step_errors.append(msg)
            errors.append(msg)

        try:
            _ = validate_model_options(spec, step.raw_options)
        except ContractValidationError as exc:
            msg = f"Step '{step.step_id}': invalid options ({exc})"
            step_errors.append(msg)
            errors.append(msg)

        meta = model_manager.get_model(spec.id)
        installed = meta is not None and meta.installed
        if not installed and spec.id not in missing_ids:
            missing_ids.append(spec.id)

        if step_errors:
            status = "invalid"
        elif not installed:
            status = "missing"
        else:
            status = "ready"
        statuses.append(
            StepValidationStatus(
                step_id=step.step_id,
                status=status,
                display_target=spec.name,
                error="; ".join(step_errors),
                resolved_model_id=spec.id,
            )
        )

    return statuses, errors, missing_ids


def validate_chain_spec(
    chain: ChainSpec,
    model_manager: ModelManager,
    *,
    offline_mode: bool = False,
) -> ChainValidationReport:
    """Validates model IDs, stem selectors, step options, and local weight availability before execution."""
    _, errors, missing_ids = inspect_chain_steps(chain.steps, model_manager)
    warnings: list[str] = []

    if missing_ids:
        if offline_mode:
            errors.append(
                f"Offline mode enabled, but {len(missing_ids)} required model(s) are not installed locally: "
                f"{', '.join(missing_ids)}"
            )
        else:
            warnings.append(f"Missing {len(missing_ids)} required model(s): {', '.join(missing_ids)}")

    return ChainValidationReport(
        valid=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        missing_model_ids=tuple(missing_ids),
    )


def load_builtin_chains(path: Path | None = None) -> list[ChainSpec]:
    """Loads curated built-in chain presets from ``chains.json`` without failing on missing catalog entries."""
    target = path if path is not None else _BUILTIN_CHAINS_PATH
    if not target.is_file():
        logger.warning("Built-in chains catalog not found: %s", target)
        return []
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        d = require_dict(raw, "chains.json")
        presets = d.get("presets", [])
        if not isinstance(presets, list):
            raise ContractValidationError("INVALID_TYPE", "chains.json presets must be a list")
    except Exception as exc:
        logger.error("Failed parsing chains catalog %s: %s", target, exc)
        return []

    loaded: list[ChainSpec] = []
    for idx, entry in enumerate(cast(list[object], presets)):
        try:
            loaded.append(ChainSpec.from_dict(entry, builtin=True))
        except Exception as exc:
            logger.warning("Skipping invalid preset #%d in %s: %s", idx, target, exc)
    return loaded
