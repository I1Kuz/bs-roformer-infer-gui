"""Authoritative built-in model catalog loader (no torch/ML imports)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from app.models.contracts import ContractValidationError, ModelSource, ModelSpec

_BUILTIN_CATALOG_PATH = Path(__file__).resolve().with_name("builtin.json")


def load_builtin_catalog(catalog_path: Path | None = None) -> dict[str, ModelSpec]:
    """Load and validate all built-in ModelSpec definitions without importing ML backends."""
    path = catalog_path if catalog_path is not None else _BUILTIN_CATALOG_PATH
    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise ContractValidationError("INVALID_CATALOG", f"Catalog at {path} must be a JSON list")

    catalog: dict[str, ModelSpec] = {}
    for entry in cast(list[object], raw_data):
        spec = ModelSpec.from_dict(entry)
        if spec.source != ModelSource.BUILTIN:
            raise ContractValidationError(
                "INVALID_CATALOG",
                f"Built-in catalog entry {spec.id!r} must have source='builtin', got {spec.source.value!r}",
            )
        if spec.id in catalog:
            raise ContractValidationError("DUPLICATE_CATALOG_ID", f"Duplicate built-in catalog model id: {spec.id!r}")
        catalog[spec.id] = spec
    return catalog
