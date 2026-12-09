from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

from app.core.validation import ContractValidationError
from app.inference.options import TypedOptions
from app.models.contracts import ModelSpec

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

ProgressCallback = Callable[[str, float, str], None]

EXPLICIT_STEM_ALIASES: Mapping[str, frozenset[str]] = {
    "vocals": frozenset({"vocals", "vocal"}),
    "instrumental": frozenset({"instrumental", "inst", "accompaniment"}),
    "drums": frozenset({"drums", "drum"}),
    "bass": frozenset({"bass"}),
    "other": frozenset({"other"}),
    "guitar": frozenset({"guitar"}),
    "piano": frozenset({"piano"}),
    "reverb": frozenset({"reverb"}),
    "dry": frozenset({"dry"}),
}

_STEM_SEP_RE = re.compile(r"[\s_-]+")


def normalize_stem_token(name: str) -> str:
    """Normalizes stem separators (space, underscore, hyphen) and case for deterministic stem matching."""
    return _STEM_SEP_RE.sub("_", name.strip().casefold()).strip("_")


class AdapterError(RuntimeError):
    """Structured error raised by a BackendAdapter."""

    def __init__(self, code: str, message: str, *, recoverable: bool = True) -> None:
        super().__init__(message)
        self.code: str = code
        self.message: str = message
        self.recoverable: bool = recoverable


def resolve_stem_mapping(
    expected_stems: tuple[str, ...],
    available_keys: Iterable[str],
    *,
    allow_extra: bool = False,
) -> dict[str, str]:
    """Matches expected spec stems against model/config output keys using exact, separator-normalized, and explicit aliases."""
    avail_list = list(available_keys)
    used_avail: set[str] = set()
    mapping: dict[str, str] = {}

    for stem in expected_stems:
        matched: str | None = None
        if stem in avail_list and stem not in used_avail:
            matched = stem
        else:
            stem_cf = stem.casefold()
            for cand in avail_list:
                if cand not in used_avail and cand.casefold() == stem_cf:
                    matched = cand
                    break
            if matched is None:
                stem_norm = normalize_stem_token(stem)
                for cand in avail_list:
                    if cand not in used_avail and normalize_stem_token(cand) == stem_norm:
                        matched = cand
                        break
            if matched is None:
                aliases = EXPLICIT_STEM_ALIASES.get(stem_cf, frozenset())
                for cand in avail_list:
                    if cand not in used_avail and cand.casefold() in aliases:
                        matched = cand
                        break
        if matched is None:
            raise AdapterError(
                "STEM_SET_MISMATCH",
                f"Expected stem {stem!r} not found in model outputs {avail_list}",
                recoverable=False,
            )
        used_avail.add(matched)
        mapping[stem] = matched

    if not allow_extra:
        unmatched = [k for k in avail_list if k not in used_avail]
        if unmatched:
            raise AdapterError(
                "STEM_SET_MISMATCH",
                f"Model produced unexpected stem(s) {unmatched} not declared in spec stems {list(expected_stems)}",
                recoverable=False,
            )
    return mapping


def validate_precision_choice(requested_precision: str) -> str:
    req = requested_precision.strip().lower()
    if req not in ("auto", "fp32", "fp16", "bf16"):
        raise ContractValidationError("INVALID_PARAMETER_VALUE", f"Unsupported precision: {requested_precision!r}")
    return req


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    architecture: str
    stems: tuple[str, ...]
    native_sample_rate: int
    canonical_channels: int
    length_tolerance_samples: int
    supports_cpu: bool
    supports_cuda: bool


@dataclass(frozen=True, slots=True)
class ResolvedArtifacts:
    """Verified local file paths passed from ArtifactStore to BackendAdapter."""

    files_by_role: Mapping[str, tuple[Path, ...]]
    primary_weights: Path
    config_file: Path | None = None

    def __post_init__(self) -> None:
        copied = {k: tuple(v) for k, v in self.files_by_role.items()}
        object.__setattr__(self, "files_by_role", MappingProxyType(copied))


@dataclass(frozen=True, slots=True)
class RawSeparationOutput:
    """Raw neural output returned by BackendAdapter before AudioPipeline validation/trim."""

    stems: Mapping[str, NDArray[np.float32]]
    actual_sample_rate: int


class BackendAdapter(Protocol):
    """Contract for all model inference backend adapters."""

    backend_id: str
    supported_architectures: frozenset[str]

    def get_capabilities(self, spec: ModelSpec) -> ModelCapabilities: ...

    def validate(self, spec: ModelSpec, options: TypedOptions, artifacts: ResolvedArtifacts) -> None: ...

    def load(
        self,
        spec: ModelSpec,
        artifacts: ResolvedArtifacts,
        device: str,
        vram_limit_gb: float,
        load_options: TypedOptions,
        progress_cb: ProgressCallback,
        precision: str = "auto",
    ) -> None: ...

    def separate(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
        options: TypedOptions,
        progress_cb: ProgressCallback,
    ) -> RawSeparationOutput: ...

    def unload(self) -> None: ...
