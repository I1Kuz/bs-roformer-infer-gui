"""Display-only model data kept outside ModelSpec so it never changes spec_digest (plan M0.1).

ModelSpec.spec_digest() hashes the whole spec, and SKIP_IF_COMPATIBLE compares it against published
manifests. Card metadata, recommendation tags, VRAM estimates and user edits therefore live here.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, cast

from app.core.logging import get_logger

logger = get_logger(__name__)

OVERLAY_VERSION = 1

VramSource = Literal["estimate", "measured"]

RECOMMENDED_TASKS: tuple[str, ...] = (
    "vocals",
    "instrumental",
    "karaoke",
    "multi_stem",
    "six_stem",
    "de_reverb",
    "denoise",
    "restoration",
)

_ROFORMER_ARCHES = frozenset(
    {"bs_roformer", "mel_band_roformer", "bs_roformer_hyperace", "bs_conformer", "mel_band_conformer"}
)

# (base_gb, gb_per_weights_gb) for default preset, batch_size=1, AMP/auto precision.
_VRAM_COEFFICIENTS: dict[str, tuple[float, float]] = {
    "roformer": (3.0, 2.5),
    "mdx23c": (3.0, 2.0),
    "scnet": (2.5, 2.0),
    "bandit": (3.0, 2.0),
    "bandit_v2": (3.0, 2.0),
    "apollo": (2.0, 2.0),
    "vr": (1.5, 1.0),
    "demucs": (3.0, 2.0),
}

VRAM_ESTIMATE_BASIS = "default preset, batch=1, precision=auto"
_VRAM_ESTIMATE_CAP_GB = 24.0


@dataclass(frozen=True, slots=True)
class ModelOverlay:
    author: str = ""
    publish_date: str = ""
    notes: str = ""
    display_name: str = ""
    description: str = ""
    recommended_tags: tuple[str, ...] = ()
    estimated_min_vram_gb: float | None = None
    vram_estimate_basis: str = ""

    def merged(self, other: ModelOverlay) -> ModelOverlay:
        """Returns self with non-empty fields of other taking precedence."""
        return ModelOverlay(
            author=other.author or self.author,
            publish_date=other.publish_date or self.publish_date,
            notes=other.notes or self.notes,
            display_name=other.display_name or self.display_name,
            description=other.description or self.description,
            recommended_tags=tuple(dict.fromkeys((*self.recommended_tags, *other.recommended_tags))),
            estimated_min_vram_gb=(
                other.estimated_min_vram_gb if other.estimated_min_vram_gb is not None else self.estimated_min_vram_gb
            ),
            vram_estimate_basis=other.vram_estimate_basis or self.vram_estimate_basis,
        )

    def with_user_edits(self, *, display_name: str, description: str) -> ModelOverlay:
        return replace(self, display_name=display_name.strip(), description=description.strip())


def _vram_family(architecture: str) -> str:
    if architecture in _ROFORMER_ARCHES:
        return "roformer"
    if architecture.startswith("htdemucs"):
        return "demucs"
    return architecture


def estimate_min_vram_gb(architecture: str, weights_bytes: int) -> float | None:
    """Conservative VRAM minimum for the default preset, rounded up to 0.5 GB. None when unknown."""
    coeffs = _VRAM_COEFFICIENTS.get(_vram_family(architecture))
    if coeffs is None or weights_bytes < 0:
        return None
    base, per_gb = coeffs
    weights_gb = weights_bytes / (1024**3)
    raw = base + per_gb * weights_gb
    rounded = math.ceil(raw * 2.0) / 2.0
    return min(_VRAM_ESTIMATE_CAP_GB, rounded)


def _str_field(d: dict[str, object], key: str, limit: int = 2000) -> str:
    val = d.get(key)
    if not isinstance(val, str):
        return ""
    return val.strip()[:limit]


def load_recommended(path: Path | None = None) -> dict[str, tuple[str, ...]]:
    """Loads recommended.json → {model_id: (task, ...)}. Unknown tasks and malformed entries are skipped."""
    target = path if path is not None else Path(__file__).resolve().parent / "catalog" / "recommended.json"
    if not target.is_file():
        return {}
    try:
        raw: object = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read recommended models list %s: %s", target, exc)
        return {}
    if not isinstance(raw, dict):
        return {}
    tasks_raw = cast(dict[str, object], raw).get("tasks")
    if not isinstance(tasks_raw, dict):
        return {}
    result: dict[str, list[str]] = {}
    for task, ids in cast(dict[str, object], tasks_raw).items():
        if task not in RECOMMENDED_TASKS:
            logger.warning("recommended.json: unknown task %r skipped", task)
            continue
        if not isinstance(ids, list):
            continue
        for mid in cast(list[object], ids):
            if isinstance(mid, str) and mid.strip():
                tags = result.setdefault(mid.strip(), [])
                if task not in tags:
                    tags.append(task)
    return {mid: tuple(tags) for mid, tags in result.items()}


class UserOverlayStore:
    """Persists user edits (local model name/description) in a tolerant JSON file outside ModelSpec."""

    def __init__(self, path: Path) -> None:
        self.path: Path = path

    def load(self) -> dict[str, ModelOverlay]:
        if not self.path.is_file():
            return {}
        try:
            raw: object = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable model overlay file %s: %s", self.path, exc)
            return {}
        if not isinstance(raw, dict):
            return {}
        d = cast(dict[str, object], raw)
        version = d.get("overlay_version")
        if version != OVERLAY_VERSION:
            logger.warning("Model overlay file version %r != %d; reading known keys only", version, OVERLAY_VERSION)
        models_raw = d.get("models")
        if not isinstance(models_raw, dict):
            return {}
        out: dict[str, ModelOverlay] = {}
        for mid, entry in cast(dict[str, object], models_raw).items():
            if not isinstance(entry, dict):
                continue
            e = cast(dict[str, object], entry)
            out[mid] = ModelOverlay(
                display_name=_str_field(e, "display_name", 200),
                description=_str_field(e, "description"),
            )
        return out

    def save(self, overlays: dict[str, ModelOverlay]) -> None:
        payload: dict[str, object] = {
            "overlay_version": OVERLAY_VERSION,
            "models": {
                mid: {"display_name": ov.display_name, "description": ov.description}
                for mid, ov in sorted(overlays.items())
                if ov.display_name or ov.description
            },
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        _ = tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        _ = tmp.replace(self.path)
