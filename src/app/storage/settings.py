import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import cast, final

from app.core.logging import get_logger
from app.core.paths import get_settings_dir
from app.inference.contracts import ClippingPolicy, ConflictPolicy, SampleRateMode
from app.inference.protocol import AudioExportFormat, InferenceDevice

logger = get_logger(__name__)

_DEPRECATED_SETTINGS_KEYS = frozenset({"create_subfolder_per_track", "overwrite_existing"})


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

                if migrated:
                    self.save()
                logger.info("Settings loaded successfully")
            except Exception as e:
                logger.error("Failed to load settings: %s", e)
        else:
            logger.info("No settings file found, using defaults")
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
