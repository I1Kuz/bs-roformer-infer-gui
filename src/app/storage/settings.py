import json
import math
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import cast, final

from app.core.logging import get_logger
from app.core.paths import get_settings_dir
from app.inference.contracts import ClippingPolicy, ConflictPolicy, SampleRateMode
from app.inference.protocol import AudioExportFormat, InferenceDevice

logger = get_logger(__name__)

_DEPRECATED_SETTINGS_KEYS = frozenset({"create_subfolder_per_track", "overwrite_existing"})

MAX_RECENT_MODELS = 10
MAX_FAVORITE_MODELS = 500
_MAX_ID_LEN = 256
_MAX_OVERRIDE_KEYS = 32
PRECISION_CHOICES: tuple[str, ...] = ("auto", "fp32", "fp16", "bf16")
MIRROR_SETTING_CHOICES: tuple[str, ...] = ("auto", "huggingface", "modelscope")

OptionScalar = int | float | bool | str | None


@dataclass(slots=True)
class AppSettings:
    input_folder: str = ""
    output_folder: str = ""
    device: str = InferenceDevice.AUTO.value
    vram_limit: float = 0.0
    selected_model: str = ""
    chunk_size_preset: str = "Auto"
    overlap: int = 4
    tta: bool = False
    batch_size: int = 1
    export_format: str = AudioExportFormat.WAV_32_FLOAT.value
    sample_rate_mode: str = SampleRateMode.MODEL_NATIVE.value
    conflict_policy: str = ConflictPolicy.NEW_RUN_DIR.value
    clipping_policy: str = ClippingPolicy.WARN_ONLY.value
    offline_mode: bool = False
    language: str = "en"
    precision: str = "auto"
    download_mirror: str = "auto"
    favorite_models: list[str] = field(default_factory=list)
    recent_models: list[str] = field(default_factory=list)
    # Last user parameter overrides keyed by architecture (e.g. {"vr": {"window_size": 1024}}).
    arch_overrides: dict[str, dict[str, OptionScalar]] = field(default_factory=dict)
    # Per-model export selection: stems to write and derived outputs to produce (absent = model defaults).
    export_stems_by_model: dict[str, list[str]] = field(default_factory=dict)
    derived_outputs_by_model: dict[str, list[str]] = field(default_factory=dict)
    preview_master_volume: float = 1.0
    preview_level_match: bool = True
    lab_batch_by_stage: bool = True
    lab_keep_intermediate: bool = False
    user_chains: list[dict[str, object]] = field(default_factory=list)


def _sanitize_id_list(raw: object, limit: int) -> tuple[list[str], bool]:
    """Keeps unique non-empty string ids (order preserved). Returns (clean, changed)."""
    if not isinstance(raw, list):
        return [], True
    clean: list[str] = []
    for item in cast(list[object], raw):
        if isinstance(item, str):
            token = item.strip()
            if token and len(token) <= _MAX_ID_LEN and token not in clean:
                clean.append(token)
    clean = clean[:limit]
    return clean, clean != raw


def _is_option_scalar(val: object) -> bool:
    if val is None or isinstance(val, (bool, int, str)):
        return not isinstance(val, str) or len(val) <= _MAX_ID_LEN
    return isinstance(val, float) and math.isfinite(val)


def _sanitize_arch_overrides(raw: object) -> tuple[dict[str, dict[str, OptionScalar]], bool]:
    if not isinstance(raw, dict):
        return {}, True
    clean: dict[str, dict[str, OptionScalar]] = {}
    for arch, opts in cast(dict[object, object], raw).items():
        if not isinstance(arch, str) or not arch.strip() or not isinstance(opts, dict):
            continue
        inner: dict[str, OptionScalar] = {}
        for key, val in cast(dict[object, object], opts).items():
            if isinstance(key, str) and key.strip() and _is_option_scalar(val) and len(inner) < _MAX_OVERRIDE_KEYS:
                inner[key] = cast(OptionScalar, val)
        if inner:
            clean[arch] = inner
    return clean, clean != raw


def _sanitize_name_map(raw: object) -> tuple[dict[str, list[str]], bool]:
    if not isinstance(raw, dict):
        return {}, True
    clean: dict[str, list[str]] = {}
    for mid, names in cast(dict[object, object], raw).items():
        if not isinstance(mid, str) or not mid.strip():
            continue
        names_clean, _ = _sanitize_id_list(names, 128)
        if isinstance(names, list):
            clean[mid] = names_clean
    return clean, clean != raw


def _sanitize_user_chains(raw: object) -> tuple[list[dict[str, object]], bool]:
    if not isinstance(raw, list):
        return [], True
    from app.inference.chains import ChainSpec

    clean: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    changed = False
    for item in cast(list[object], raw):
        if len(clean) >= 50:
            changed = True
            break
        try:
            spec = ChainSpec.from_dict(item, builtin=False)
            if spec.id in seen_ids:
                changed = True
                continue
            seen_ids.add(spec.id)
            clean.append(spec.to_dict())
        except Exception:
            changed = True
    return clean, changed or len(clean) != len(cast(list[object], raw))


@final
class SettingsManager:
    def __init__(self) -> None:
        self.settings_file: Path = get_settings_dir() / "settings.json"
        self.settings: AppSettings = AppSettings()
        self.load()

    def load(self) -> None:
        if self.settings_file.exists():
            try:
                with open(self.settings_file, encoding="utf-8") as f:
                    raw_data: object = json.load(f)

                migrated = False
                if isinstance(raw_data, dict):
                    raw_dict = cast(dict[str, object], raw_data)
                    for legacy_key in _DEPRECATED_SETTINGS_KEYS:
                        if legacy_key in raw_dict:
                            _ = raw_dict.pop(legacy_key, None)
                            migrated = True

                    defaults = AppSettings()
                    for field in fields(AppSettings):
                        if field.name not in raw_dict:
                            continue
                        val = raw_dict[field.name]
                        def_val = getattr(defaults, field.name)
                        if isinstance(def_val, float) and isinstance(val, (int, float)) and not isinstance(val, bool):
                            object.__setattr__(self.settings, field.name, float(val))
                        elif type(val) is type(def_val):
                            object.__setattr__(self.settings, field.name, val)

                    # Sanitize policy enums on load
                    if self.settings.conflict_policy not in {c.value for c in ConflictPolicy}:
                        self.settings.conflict_policy = ConflictPolicy.NEW_RUN_DIR.value
                        migrated = True
                    if self.settings.clipping_policy not in {c.value for c in ClippingPolicy}:
                        self.settings.clipping_policy = ClippingPolicy.WARN_ONLY.value
                        migrated = True
                    if self.settings.sample_rate_mode not in {s.value for s in SampleRateMode}:
                        self.settings.sample_rate_mode = SampleRateMode.MODEL_NATIVE.value
                        migrated = True
                    if self.settings.batch_size < 1 or self.settings.batch_size > 16:
                        self.settings.batch_size = max(1, min(16, self.settings.batch_size))
                        migrated = True
                    if self.settings.precision not in PRECISION_CHOICES:
                        self.settings.precision = "auto"
                        migrated = True
                    if self.settings.download_mirror not in MIRROR_SETTING_CHOICES:
                        self.settings.download_mirror = "auto"
                        migrated = True
                    if not math.isfinite(self.settings.preview_master_volume):
                        self.settings.preview_master_volume = 1.0
                        migrated = True
                    else:
                        clamped_vol = max(0.0, min(1.0, float(self.settings.preview_master_volume)))
                        if clamped_vol != self.settings.preview_master_volume:
                            self.settings.preview_master_volume = clamped_vol
                            migrated = True
                    migrated = self._sanitize_collections(raw_dict) or migrated

                if migrated:
                    self.save()
                logger.info("Settings loaded successfully")
            except Exception as e:
                logger.error("Failed to load settings: %s", e)
        else:
            logger.info("No settings file found, using defaults")
            self.save()

    def _sanitize_collections(self, raw_dict: dict[str, object]) -> bool:
        """Validates list/dict settings element-wise; the generic loader only checks the container type."""
        changed = False
        s = self.settings
        if "favorite_models" in raw_dict:
            s.favorite_models, c = _sanitize_id_list(raw_dict["favorite_models"], MAX_FAVORITE_MODELS)
            changed = changed or c
        if "recent_models" in raw_dict:
            s.recent_models, c = _sanitize_id_list(raw_dict["recent_models"], MAX_RECENT_MODELS)
            changed = changed or c
        if "arch_overrides" in raw_dict:
            s.arch_overrides, c = _sanitize_arch_overrides(raw_dict["arch_overrides"])
            changed = changed or c
        if "export_stems_by_model" in raw_dict:
            s.export_stems_by_model, c = _sanitize_name_map(raw_dict["export_stems_by_model"])
            changed = changed or c
        if "derived_outputs_by_model" in raw_dict:
            s.derived_outputs_by_model, c = _sanitize_name_map(raw_dict["derived_outputs_by_model"])
            changed = changed or c
        if "user_chains" in raw_dict:
            s.user_chains, c = _sanitize_user_chains(raw_dict["user_chains"])
            changed = changed or c
        return changed

    def reconcile_model_ids(self, resolve_fn: Callable[[str], str], known_ids: Collection[str]) -> bool:
        """Migrates legacy ids in favorites/recents/per-model maps and drops ids absent from the catalog."""
        known = set(known_ids)
        s = self.settings

        def _map_list(ids: list[str]) -> list[str]:
            out: list[str] = []
            for mid in ids:
                resolved = resolve_fn(mid) or mid
                if resolved in known and resolved not in out:
                    out.append(resolved)
            return out

        def _map_dict(d: dict[str, list[str]]) -> dict[str, list[str]]:
            out: dict[str, list[str]] = {}
            for mid, names in d.items():
                resolved = resolve_fn(mid) or mid
                if resolved in known:
                    out[resolved] = names
            return out

        new_fav = _map_list(s.favorite_models)
        new_recent = _map_list(s.recent_models)[:MAX_RECENT_MODELS]
        new_export = _map_dict(s.export_stems_by_model)
        new_derived = _map_dict(s.derived_outputs_by_model)
        changed = (
            new_fav != s.favorite_models
            or new_recent != s.recent_models
            or new_export != s.export_stems_by_model
            or new_derived != s.derived_outputs_by_model
        )
        if changed:
            s.favorite_models = new_fav
            s.recent_models = new_recent
            s.export_stems_by_model = new_export
            s.derived_outputs_by_model = new_derived
            self.save()
        return changed

    def toggle_favorite(self, model_id: str) -> bool:
        """Returns True when the model became a favorite."""
        favs = self.settings.favorite_models
        if model_id in favs:
            favs.remove(model_id)
            result = False
        else:
            favs.append(model_id)
            del favs[MAX_FAVORITE_MODELS:]
            result = True
        self.save()
        return result

    def push_recent(self, model_id: str) -> None:
        recent = [mid for mid in self.settings.recent_models if mid != model_id]
        recent.insert(0, model_id)
        self.settings.recent_models = recent[:MAX_RECENT_MODELS]
        self.save()

    def migrate_selected_model(self, resolve_fn: Callable[[str], str]) -> bool:
        """Migrates legacy selected_model IDs using ModelManager's legacy_ids mapping."""
        current = self.settings.selected_model
        if not current:
            return False
        resolved = resolve_fn(current)
        if resolved and resolved != current:
            logger.info("Migrated legacy selected_model %r -> %r", current, resolved)
            self.settings.selected_model = resolved
            self.save()
            return True
        return False

    def save(self) -> None:
        try:
            self.settings_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.settings_file, "w", encoding="utf-8") as f:
                json.dump(asdict(self.settings), f, indent=4)
            logger.info("Settings saved successfully")
        except Exception as e:
            logger.error("Failed to save settings: %s", e)
