from __future__ import annotations

from app.core.validation import ContractValidationError
from app.inference.adapters.base import (
    AdapterError,
    BackendAdapter,
    ModelCapabilities,
    ProgressCallback,
    RawSeparationOutput,
    ResolvedArtifacts,
    resolve_stem_mapping,
)
from app.inference.adapters.demucs import DemucsAdapter
from app.inference.adapters.pymss_adapter import PyMSSAdapter


def create_adapter(backend_id: str) -> BackendAdapter:
    """Instantiates the BackendAdapter registered for backend_id."""
    if backend_id == PyMSSAdapter.backend_id:
        return PyMSSAdapter()
    if backend_id == DemucsAdapter.backend_id:
        return DemucsAdapter()
    raise ContractValidationError("UNKNOWN_BACKEND", f"No BackendAdapter registered for backend_id={backend_id!r}")


__all__ = [
    "AdapterError",
    "BackendAdapter",
    "DemucsAdapter",
    "ModelCapabilities",
    "ProgressCallback",
    "PyMSSAdapter",
    "RawSeparationOutput",
    "ResolvedArtifacts",
    "create_adapter",
    "resolve_stem_mapping",
]
