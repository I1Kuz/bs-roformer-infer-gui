from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

from app.inference.options import TypedOptions
from app.models.contracts import ModelSpec

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

ProgressCallback = Callable[[str, float, str], None]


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
