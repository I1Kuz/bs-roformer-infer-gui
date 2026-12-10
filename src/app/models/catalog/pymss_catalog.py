"""Catalog loader that translates packaged PyMSS model_catalog.json into ModelSpec entries (no torch/pymss import)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import MappingProxyType
from typing import cast

from app.core.paths import get_python_exe, get_src_dir
from app.models.contracts import (
    BACKEND_SUPPORTED_ARCHITECTURES,
    SCHEMA_VERSION,
    ArtifactSpec,
    AudioContractSpec,
    DerivedOutputSpec,
    DeviceSupportSpec,
    IntegrityLevel,
    ModelPresetSpec,
    ModelSource,
    ModelSpec,
    ParameterFieldSpec,
    sha256_canonical_json,
)
from app.models.overlay import ModelOverlay

_HF_BASE_URL = "https://huggingface.co/pymss-project/pymss-models/resolve/main"
_MS_BASE_URL = "https://www.modelscope.cn/models/pymss-project/pymss-models/resolve/master"

# Legacy BS-RoFormer IDs from pre-consolidation releases mapped to matching PyMSS model names.
_LEGACY_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "deverb_bs_roformer_8_384dim_10depth.ckpt": ("roformer-model-bs-roformer-de-reverb",),
    "BS-Roformer-Resurrection-Inst.ckpt": ("roformer-model-bs-roformer-instrumental-resurrection-by-unwa",),
    "BS-Roformer-SW.ckpt": ("roformer-model-bs-roformer-sw-by-jarredou",),
    "model_chorus_bs_roformer_ep_267_sdr_24.1275.ckpt": ("roformer-model-bs-roformer-chorus-male-female-by-sucial",),
    "bs_roformer_male_female_by_aufr33_sdr_7.2889.ckpt": ("roformer-model-bs-roformer-male-female-by-aufr33",),
    "BS-Roformer-Resurrection.ckpt": ("roformer-model-bs-roformer-vocals-resurrection-by-unwa",),
    "bs_roformer_revive2.ckpt": ("roformer-model-bs-roformer-vocals-revive-v2-by-unwa",),
    "bs_roformer_revive3e.ckpt": ("roformer-model-bs-roformer-vocals-revive-v3e-by-unwa",),
    "bs_roformer_revive.ckpt": ("roformer-model-bs-roformer-vocals-revive-by-unwa",),
    "bs_roformer_vocals_gabox.ckpt": ("roformer-model-bs-roformer-vocals-by-gabox",),
}

_SAFE_TOKEN_STRIP_RE = re.compile(r"[^a-zA-Z0-9_-]")
_PAREN_RE = re.compile(r"\([^)]*\)")


def _locate_pymss_catalog_json() -> Path | None:
    src_copy = get_src_dir() / "app" / "models" / "catalog" / "pymss_model_catalog.json"
    if src_copy.is_file():
        return src_copy

    spec = importlib.util.find_spec("pymss")
    if spec is not None and spec.origin is not None:
        candidate = Path(spec.origin).resolve().parent / "resources" / "model_catalog.json"
        if candidate.is_file():
            return candidate

    # Frozen GUI distributions keep pymss inside the external runtime/python.exe environment.
    py_dir = get_python_exe().resolve().parent
    for site_base in (py_dir / "Lib" / "site-packages", py_dir.parent / "Lib" / "site-packages"):
        candidate = site_base / "pymss" / "resources" / "model_catalog.json"
        if candidate.is_file():
            return candidate
    return None


def _sanitize_model_slug(raw_name: str) -> str:
    stem = Path(raw_name).stem.lower()
    slug = re.sub(r"[^a-z0-9._-]", "-", stem).strip("._-") or "model"
    while ".." in slug:
        slug = slug.replace("..", "-")
    return slug[:90].strip("._-") or "model"


def _parse_stems(target_stem: str, primary_cat: str, secondary_cat: str) -> tuple[str, ...]:
    cleaned = _PAREN_RE.sub("", target_stem).strip()
    if cleaned:
        raw_parts = [p.strip() for p in re.split(r"[/,]", cleaned) if p.strip()]
        stems: list[str] = []
        seen_ci: set[str] = set()
        for part in raw_parts:
            tok = _SAFE_TOKEN_STRIP_RE.sub("_", part.lower()).strip("_-")[:64]
            if tok and tok.casefold() not in seen_ci:
                seen_ci.add(tok.casefold())
                stems.append(tok)
        if stems:
            # Dual "vocals / instrumental" single-target entries keep target + derived complement
            if stems == ["vocals", "instrumental"] and secondary_cat == "vocal_instrumental_dual":
                return ("vocals",)
            if stems == ["instrumental", "vocals"] and secondary_cat == "vocal_instrumental_dual":
                return ("instrumental",)
            return tuple(stems)

    if primary_cat == "instrumental":
        return ("instrumental",)
    if primary_cat == "karaoke":
        return ("vocals",)
    if secondary_cat in ("dereverb", "dereverb_deecho", "vr_dereverb", "vr_deecho", "vr_deecho_dereverb"):
        return ("dry",)
    if secondary_cat in ("audio_restoration",):
        return ("restored",)
    return ("vocals",)


def format_pymss_category(primary_cat: str, secondary_cat: str) -> str:
    """Normalizes PyMSS primary/secondary categories into concise UI filter categories."""
    if secondary_cat in ("dereverb", "dereverb_deecho", "vr_dereverb", "vr_deecho", "vr_deecho_dereverb"):
        return "De-Reverb / Echo"
    if secondary_cat in ("noise_bleed_control", "crowd_removal", "vr_denoise", "vr_harmonic_noise"):
        return "De-Bleed / Denoise"
    if secondary_cat == "audio_restoration":
        return "Restoration"
    if primary_cat == "karaoke" or secondary_cat in ("vr_karaoke", "vr_backing_vocal"):
        return "Karaoke"
    if primary_cat == "instrumental" or secondary_cat == "vr_instrumental_extraction":
        return "Instrumental"
    if primary_cat == "music_stems" or secondary_cat in ("four_stem", "six_stem", "mega_53_stems", "dnr_stems", "drum_stems"):
        return "Multi-Stem"
    if primary_cat in ("vocal", "single_instrument", "legacy_vr"):
        return "Vocals / Stems"
    if primary_cat == "spatial":
        return "Spatial"
    return "Experimental"


def parameter_schema_for_arch(arch: str) -> tuple[MappingProxyType[str, ParameterFieldSpec], tuple[ModelPresetSpec, ...]]:
    if arch in ("bs_roformer", "mel_band_roformer", "bs_roformer_hyperace", "bs_conformer", "mel_band_conformer"):
        schema = MappingProxyType(
            {
                "chunk_preset": ParameterFieldSpec(
                    type="enum",
                    unit="preset",
                    default="auto",
                    enum=("auto", "small", "medium", "big", "huge"),
                ),
                "roformer_overlap": ParameterFieldSpec(type="int", unit="steps", default=4, min=1, max=16),
                "batch_size": ParameterFieldSpec(type="int", unit="chunks", default=1, min=1, max=16),
                "tta": ParameterFieldSpec(type="bool", unit="flag", default=False),
            }
        )
        presets = (
            ModelPresetSpec("fast", "Fast", {"chunk_preset": "small", "roformer_overlap": 2, "batch_size": 1, "tta": False}),
            ModelPresetSpec("balanced", "Balanced", {"chunk_preset": "auto", "roformer_overlap": 4, "batch_size": 1, "tta": False}),
            ModelPresetSpec("quality", "Quality (TTA)", {"chunk_preset": "big", "roformer_overlap": 8, "batch_size": 1, "tta": True}),
        )
        return schema, presets

    if arch == "mdx23c":
        schema = MappingProxyType(
            {
                "chunk_samples": ParameterFieldSpec(
                    type="int", unit="samples", default=None, min=16384, max=2000000, nullable=True
                ),
                "mdx_overlap": ParameterFieldSpec(
                    type="int", unit="steps", default=None, min=1, max=16, nullable=True
                ),
                "batch_size": ParameterFieldSpec(type="int", unit="chunks", default=1, min=1, max=16),
                "tta": ParameterFieldSpec(type="bool", unit="flag", default=False),
            }
        )
        presets = (
            ModelPresetSpec("balanced", "Balanced", {"chunk_samples": None, "mdx_overlap": None, "batch_size": 1, "tta": False}),
            ModelPresetSpec("quality", "Quality (TTA)", {"chunk_samples": None, "mdx_overlap": None, "batch_size": 1, "tta": True}),
        )
        return schema, presets

    if arch == "scnet":
        schema = MappingProxyType(
            {
                "chunk_samples": ParameterFieldSpec(
                    type="int", unit="samples", default=None, min=16384, max=2000000, nullable=True
                ),
                "scnet_overlap": ParameterFieldSpec(
                    type="int", unit="steps", default=None, min=1, max=16, nullable=True
                ),
                "batch_size": ParameterFieldSpec(type="int", unit="chunks", default=1, min=1, max=16),
                "tta": ParameterFieldSpec(type="bool", unit="flag", default=False),
            }
        )
        presets = (
            ModelPresetSpec("balanced", "Balanced", {"chunk_samples": None, "scnet_overlap": None, "batch_size": 1, "tta": False}),
            ModelPresetSpec("quality", "Quality (TTA)", {"chunk_samples": None, "scnet_overlap": None, "batch_size": 1, "tta": True}),
        )
        return schema, presets

    if arch in ("bandit", "bandit_v2"):
        schema = MappingProxyType(
            {
                "chunk_samples": ParameterFieldSpec(
                    type="int", unit="samples", default=None, min=16384, max=2000000, nullable=True
                ),
                "overlap_steps": ParameterFieldSpec(
                    type="int", unit="steps", default=None, min=1, max=16, nullable=True
                ),
                "batch_size": ParameterFieldSpec(type="int", unit="chunks", default=1, min=1, max=16),
                "tta": ParameterFieldSpec(type="bool", unit="flag", default=False),
            }
        )
        presets = (
            ModelPresetSpec("balanced", "Balanced", {"chunk_samples": None, "overlap_steps": None, "batch_size": 1, "tta": False}),
        )
        return schema, presets

    if arch == "apollo":
        schema = MappingProxyType(
            {
                "chunk_samples": ParameterFieldSpec(
                    type="int", unit="samples", default=None, min=16384, max=2000000, nullable=True
                ),
                "overlap_steps": ParameterFieldSpec(
                    type="int", unit="steps", default=None, min=1, max=16, nullable=True
                ),
                "batch_size": ParameterFieldSpec(type="int", unit="chunks", default=1, min=1, max=16),
            }
        )
        presets = (
            ModelPresetSpec("balanced", "Balanced", {"chunk_samples": None, "overlap_steps": None, "batch_size": 1}),
        )
        return schema, presets

    # vr
    schema = MappingProxyType(
        {
            "window_size": ParameterFieldSpec(type="int", unit="bins", default=512, min=256, max=2048),
            "aggression": ParameterFieldSpec(type="int", unit="percent", default=5, min=0, max=50),
            "batch_size": ParameterFieldSpec(type="int", unit="chunks", default=2, min=1, max=16),
            "tta": ParameterFieldSpec(type="bool", unit="flag", default=False),
        }
    )
    presets = (
        ModelPresetSpec("balanced", "Balanced", {"window_size": 512, "aggression": 5, "batch_size": 2, "tta": False}),
        ModelPresetSpec("quality", "Quality (TTA)", {"window_size": 512, "aggression": 5, "batch_size": 2, "tta": True}),
    )
    return schema, presets


def _build_derived_for_stems(stems: tuple[str, ...], primary_cat: str) -> tuple[DerivedOutputSpec, ...]:
    if len(stems) != 1:
        return ()
    target = stems[0].casefold()
    if primary_cat == "instrumental" or target == "instrumental":
        return (
            DerivedOutputSpec(
                name="vocals_complement",
                operation="mixture_minus",
                sources=(stems[0],),
                default_enabled=True,
            ),
        )
    if target in ("vocals", "vocal"):
        return (
            DerivedOutputSpec(
                name="instrumental",
                operation="mixture_minus",
                sources=(stems[0],),
                default_enabled=True,
            ),
        )
    if target in ("dry", "noreverb", "restored"):
        return ()
    return ()


def _catalog_text(item: dict[str, object], key: str, limit: int = 2000) -> str:
    val = item.get(key)
    return val.strip()[:limit] if isinstance(val, str) else ""


def _resolve_target_override(raw_override: str, stems: tuple[str, ...]) -> str | None:
    """Returns the override only when it names the single declared target stem (case-insensitive)."""
    override = raw_override.strip()
    if not override or len(stems) != 1:
        return None
    if override.casefold() != stems[0].casefold():
        return None
    return override


def load_pymss_catalog(catalog_path: Path | None = None) -> tuple[dict[str, ModelSpec], dict[str, str]]:
    """Loads PyMSS packaged models into validated ModelSpecs + UI category map without importing torch."""
    specs, ui_categories, _extras = load_pymss_catalog_full(catalog_path)
    return specs, ui_categories


def load_pymss_catalog_full(
    catalog_path: Path | None = None,
) -> tuple[dict[str, ModelSpec], dict[str, str], dict[str, ModelOverlay]]:
    """Like load_pymss_catalog, plus display-only card metadata (author/publish_date/notes) per model id."""
    path = catalog_path if catalog_path is not None else _locate_pymss_catalog_json()
    if path is None or not path.is_file():
        return {}, {}, {}

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}, {}, {}

    models_raw = cast(dict[str, object], raw).get("models", [])
    if not isinstance(models_raw, list):
        return {}, {}, {}

    supported_pymss_arches = BACKEND_SUPPORTED_ARCHITECTURES["pymss_engine"]
    specs: dict[str, ModelSpec] = {}
    ui_categories: dict[str, str] = {}
    extras: dict[str, ModelOverlay] = {}
    used_ids: set[str] = set()

    for raw_entry in cast(list[object], models_raw):
        if not isinstance(raw_entry, dict):
            continue
        item = cast(dict[str, object], raw_entry)
        if not bool(item.get("supported", False)):
            continue
        arch = str(item.get("model_type") or "").strip()
        # Exclude Demucs family (owned by DemucsAdapter) and unsupported architectures cleanly
        if arch not in supported_pymss_arches:
            continue

        raw_name = str(item.get("name") or "").strip()
        relpath = str(item.get("relpath") or "").strip()
        config_relpath = str(item.get("config_relpath") or "").strip()
        sha256 = item.get("sha256")
        size_bytes = int(cast(int, item.get("size_bytes") or 0))
        if not raw_name or not relpath or not isinstance(sha256, str) or len(sha256) != 64 or size_bytes <= 0:
            continue
        if arch != "vr" and not config_relpath:
            continue

        base_slug = _sanitize_model_slug(raw_name)
        candidate_id = f"dynamic.pymss_engine.{arch}.{base_slug}"[:128].strip("._-")
        if candidate_id in used_ids:
            suffix = sha256[:8]
            prefix = f"dynamic.pymss_engine.{arch}."
            max_slug_len = max(8, 128 - len(prefix) - len(suffix) - 1)
            candidate_id = f"{prefix}{base_slug[:max_slug_len]}-{suffix}"[:128].strip("._-")
        used_ids.add(candidate_id)

        primary_cat = str(item.get("primary_category") or "")
        secondary_cat = str(item.get("secondary_category") or "")
        stems = _parse_stems(str(item.get("target_stem") or ""), primary_cat, secondary_cat)
        derived = _build_derived_for_stems(stems, primary_cat)
        schema, presets = parameter_schema_for_arch(arch)

        weight_filename = Path(relpath).name
        weight_urls = (f"{_HF_BASE_URL}/{relpath}", f"{_MS_BASE_URL}/{relpath}")
        artifacts: list[ArtifactSpec] = [
            ArtifactSpec(
                role="weights",
                filename=weight_filename,
                size_bytes=size_bytes,
                sha256=sha256.lower(),
                provider="pymss_models",
                urls=weight_urls,
                required=True,
            )
        ]

        if arch != "vr" and config_relpath:
            cfg_filename = Path(config_relpath).name
            # Guard Windows case-insensitive filename collisions if config name matches weights name
            if cfg_filename.casefold() == weight_filename.casefold():
                cfg_filename = f"{Path(cfg_filename).stem}_cfg{Path(cfg_filename).suffix}"
            cfg_urls = (f"{_HF_BASE_URL}/{config_relpath}", f"{_MS_BASE_URL}/{config_relpath}")
            artifacts.append(
                ArtifactSpec(
                    role="config",
                    filename=cfg_filename,
                    size_bytes=0,
                    sha256=None,
                    provider="pymss_models",
                    urls=cfg_urls,
                    required=True,
                )
            )

        rev_hash = sha256_canonical_json({"relpath": relpath, "sha256": sha256})[:12]
        aliases: list[str] = []
        seen_alias: set[str] = {candidate_id}
        for legacy_alias in _LEGACY_NAME_ALIASES.get(raw_name, ()):
            if legacy_alias not in seen_alias:
                aliases.append(legacy_alias)
                seen_alias.add(legacy_alias)
        for cat_alias in cast(list[object], item.get("aliases") or []):
            if isinstance(cat_alias, str) and cat_alias.strip() and cat_alias.strip() not in seen_alias:
                aliases.append(cat_alias.strip())
                seen_alias.add(cat_alias.strip())

        display_name = Path(raw_name).stem.replace("_", " ")
        spec = ModelSpec(
            schema_version=SCHEMA_VERSION,
            id=candidate_id,
            revision=f"dynamic-{rev_hash}",
            name=display_name,
            architecture=arch,
            backend_id="pymss_engine",
            source=ModelSource.BACKEND_DYNAMIC,
            integrity_level=IntegrityLevel.SIZE_ONLY,
            stems=stems,
            derived_outputs=derived,
            audio_contract=AudioContractSpec(
                native_sample_rate=44100,
                canonical_channels=2,
                supported_channels=("mono", "stereo"),
                stereo_to_mono_policy="average",
                length_tolerance_samples=512,
            ),
            device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True, measured_min_vram_gb=None),
            parameter_schema=schema,
            presets=presets,
            measured_benchmarks=(),
            artifacts=tuple(artifacts),
            legacy_ids=tuple(aliases),
            target_instrument_override=_resolve_target_override(
                _catalog_text(item, "target_instrument_override", 64), stems
            ),
        )
        specs[spec.id] = spec
        ui_categories[spec.id] = format_pymss_category(primary_cat, secondary_cat)
        extras[spec.id] = ModelOverlay(
            author=_catalog_text(item, "author", 200),
            publish_date=_catalog_text(item, "publish_date", 32),
            notes=_catalog_text(item, "notes"),
        )

    return specs, ui_categories, extras
