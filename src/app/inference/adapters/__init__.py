from __future__ import annotations

from app.core.validation import ContractValidationError
from app.inference.adapters.base import (
    BackendAdapter,
    ModelCapabilities,
    ProgressCallback,
    RawSeparationOutput,
    ResolvedArtifacts,
)
from app.inference.adapters.bs_roformer import AdapterError, BsRoformerAdapter


def create_adapter(backend_id: str) -> BackendAdapter:
    """Instantiates the BackendAdapter registered for backend_id."""
    if backend_id == BsRoformerAdapter.backend_id:
        return BsRoformerAdapter()
    raise ContractValidationError("UNKNOWN_BACKEND", f"No BackendAdapter registered for backend_id={backend_id!r}")


__all__ = [
    "AdapterError",
    "BackendAdapter",
    "BsRoformerAdapter",
    "ModelCapabilities",
    "ProgressCallback",
    "RawSeparationOutput",
    "ResolvedArtifacts",
    "create_adapter",
]
