"""Toolkit-independent application controller used by the WebView2 UI.

All public methods are thread-safe, take/return JSON-friendly values and never touch a GUI toolkit.
Asynchronous changes (job progress, downloads, boot steps) are reported through ``emit(kind, payload)``.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, final

from app.audio.scanner import SUPPORTED_EXTENSIONS, scan_audio_files
from app.audio_engine.client import AudioPlayerClient
from app.core.hardware import HardwareDetector
from app.core.i18n import LANGUAGE_DISPLAY_NAMES, ModelDialogTranslations, get_translations, set_current_language
from app.core.logging import get_logger
from app.core.paths import get_app_data_dir
from app.core.validation import ContractValidationError
from app.inference.artifacts import ArtifactError, IntegrityReport, IntegrityStatus
from app.inference.contracts import (
    ArtifactPolicy,
    ClippingPolicy,
    ConflictPolicy,
    DevicePolicy,
    ExportPolicy,
    SampleRateMode,
)
from app.inference.job import CHUNK_PRESETS, Job, JobStatus, get_chunk_preset_key
from app.inference.job_builder import (
    COMMON_CONTROL_KEYS,
    apply_option_overrides,
    build_raw_options_for_spec,
    matching_preset_id,
    parse_option_text,
)
from app.inference.options import allowed_precisions, coerce_precision
from app.inference.protocol import AudioExportFormat, InferenceDevice
from app.inference.queue_manager import QueueManager
from app.models.addons import AddonError, AddonManager
from app.models.benchmarks import BenchmarkStore
from app.models.contracts import ModelSource, ModelSpec
from app.models.download_queue import DownloadEvent, DownloadQueue
from app.models.local_store import LocalImportError, LocalStoragePolicy, find_sibling_config
from app.models.manager import ModelManager, ModelMetadata
from app.storage.settings import MIRROR_SETTING_CHOICES, PRECISION_CHOICES, SettingsManager
from app.ui_core.bench import BenchController
from app.ui_core.errors import ControllerError, Emit
from app.ui_core.lab import LabController
from app.ui_core.mixer import MixerController
from app.ui_core.params import compact_overrides, extra_param_keys, format_value, resolve_export_selection

logger = get_logger(__name__)

LOCAL_ARCHITECTURES: tuple[str, ...] = (
    "mel_band_roformer",
    "bs_roformer",
    "mdx23c",
    "scnet",
    "bandit_v2",
    "bandit",
    "vr",
)


def _format_integrity_report(mt: ModelDialogTranslations, name: str, report: IntegrityReport) -> str:
    details = "\n".join(
        f"• {c.filename} [{c.role}]: {c.status}" + (f" — {c.detail}" if c.detail else "")
        for c in report.checks
        if c.status != "ok"
    )
    if report.status == IntegrityStatus.OK:
        return mt.verify_ok_fmt.format(name=name)
    if report.status == IntegrityStatus.UNVERIFIABLE:
        return mt.verify_unverifiable_fmt.format(name=name, details=details)
    if report.status == IntegrityStatus.CORRUPTED:
        return mt.verify_corrupted_fmt.format(name=name, details=details)
    if report.status == IntegrityStatus.PARTIAL:
        return mt.verify_partial_fmt.format(name=name, details=details)
    return mt.verify_missing_fmt.format(name=name)

# Settings the UI may change directly, with their validators.
_ENUM_SETTINGS: dict[str, tuple[str, ...]] = {
    "device": tuple(d.value for d in InferenceDevice),
    "export_format": tuple(f.value for f in AudioExportFormat),
    "sample_rate_mode": tuple(m.value for m in SampleRateMode),
    "conflict_policy": tuple(c.value for c in ConflictPolicy),
    "clipping_policy": tuple(c.value for c in ClippingPolicy),
    "precision": tuple(PRECISION_CHOICES),
    "download_mirror": tuple(MIRROR_SETTING_CHOICES),
    "language": tuple(LANGUAGE_DISPLAY_NAMES.keys()),
    "chunk_size_preset": tuple(p.key for p in CHUNK_PRESETS),
}
_BOOL_SETTINGS = frozenset({"tta", "offline_mode"})
_INT_SETTINGS: dict[str, tuple[int, int]] = {"overlap": (1, 16), "batch_size": (1, 16)}
_FLOAT_SETTINGS: dict[str, tuple[float, float]] = {"vram_limit": (0.0, 256.0)}
_PATH_SETTINGS = frozenset({"input_folder", "output_folder"})


# Audio/telemetry settings validated above; UI error type lives in app.ui_core.errors.


def job_to_dict(job: Job) -> dict[str, Any]:
    out_dir = job.result.output_dir if job.result is not None else job.output_dir
    return {
        "id": job.id,
        "file": Path(job.input_file).name,
        "input_file": job.input_file,
        "model_id": job.model_id,
        "status": job.status.value,
        "phase": job.phase.value,
        "status_text": job.status_text or "",
        "progress": round(float(job.progress), 4),
        "progress_text": job.progress_str,
        "error": (job.error_detail.message if job.error_detail is not None else job.error) or "",
        "output_dir": out_dir,
        "files": len(job.result.created_files) if job.result is not None else 0,
    }


@final
class AppController:
    def __init__(
        self,
        *,
        settings_manager: SettingsManager | None = None,
        model_manager: ModelManager | None = None,
        hardware: HardwareDetector | None = None,
        queue_manager: QueueManager | None = None,
        player_client: AudioPlayerClient | None = None,
        emit: Emit | None = None,
    ) -> None:
        self._lock: threading.RLock = threading.RLock()
        self._emit_fn: Emit | None = emit
        self.settings_manager: SettingsManager = settings_manager or SettingsManager()
        self.settings = self.settings_manager.settings
        set_current_language(self.settings.language)
        self.model_manager: ModelManager = model_manager or ModelManager()
        self.hardware: HardwareDetector = hardware or HardwareDetector()
        self.benchmark_store: BenchmarkStore = BenchmarkStore(
            self.model_manager.get_managed_cache_dir().parent / "benchmarks.json"
        )
        self.model_manager.set_measured_vram_provider(self._measured_vram_for)
        self.queue_manager: QueueManager = queue_manager or QueueManager(self.settings, self._on_job_updated)
        if queue_manager is not None:
            queue_manager.on_job_updated = self._on_job_updated
        self.downloads: DownloadQueue = DownloadQueue(self.model_manager, self._on_download_event)
        self._download_progress: dict[str, float] = {}
        self.worker_state: str = "starting"  # starting | online | offline
        self.boot_message: str = ""
        self._closed: bool = False
        self._verify_lock: threading.Lock = threading.Lock()
        self._verify_cancel: threading.Event | None = None
        self._verify_model_id: str | None = None
        self.mixer: MixerController = MixerController(
            settings_manager=self.settings_manager,
            model_manager=self.model_manager,
            queue_manager=self.queue_manager,
            client=player_client,
            emit=self._emit,
        )
        self.addons: AddonManager = AddonManager(emit=self._emit)
        self.lab: LabController = LabController(
            settings_manager=self.settings_manager,
            model_manager=self.model_manager,
            queue_manager=self.queue_manager,
            mixer_controller=self.mixer,
            emit=self._emit,
            addon_ready=self.addons.is_ready,
        )
        self.bench: BenchController = BenchController(
            settings_manager=self.settings_manager,
            model_manager=self.model_manager,
            queue_manager=self.queue_manager,
            benchmark_store=self.benchmark_store,
            mixer_controller=self.mixer,
            emit=self._emit,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def set_emitter(self, emit: Emit | None) -> None:
        self._emit_fn = emit
        self.mixer.set_emitter(self._emit)
        self.lab.set_emitter(self._emit)
        self.bench.set_emitter(self._emit)
        self.addons.set_emitter(self._emit)

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        fn = self._emit_fn
        if fn is None:
            return
        try:
            fn(kind, payload)
        except Exception:
            logger.debug("UI emit failed for %s", kind, exc_info=True)

    def _boot_step(self, message: str) -> None:
        self.boot_message = message
        self._emit("boot", {"message": message, "worker": self.worker_state})

    def boot(self) -> bool:
        """Blocking startup (call from a background thread): worker, hardware, registry, settings migration."""
        t = get_translations()
        self._boot_step(t.loading.starting_worker)
        ok = self.queue_manager.start()
        if ok and self.queue_manager.client.ready_payload is not None:
            self.model_manager.apply_ready_payload(self.queue_manager.client.ready_payload)
        self.worker_state = "online" if ok else "offline"
        self._boot_step(t.loading.detecting_hw)
        with contextlib.suppress(Exception):
            _ = self.hardware.detect()
        if ok:
            self._boot_step(t.loading.fetching_registry)
            with contextlib.suppress(Exception):
                _ = self.model_manager.fetch_registry()
        with self._lock:
            self._migrate_settings()
        self._emit("boot_done", {"ok": ok})
        self._emit("state", self.get_state())
        return ok

    def _migrate_settings(self) -> None:
        mm = self.model_manager
        _ = self.settings_manager.migrate_selected_model(mm.resolve_model_id)
        if self.settings_manager.reconcile_model_ids(mm.resolve_model_id, mm.specs.keys()):
            self.settings_manager.save()
        mm.set_mirror_preference(self.settings.download_mirror)
        if not self.settings.selected_model or mm.get_model_spec(self.settings.selected_model) is None:
            default_id = self._pick_default_model_id()
            if default_id:
                self.settings.selected_model = default_id
                self.settings_manager.save()
        if self.hardware.cuda_available and self.settings.device in (InferenceDevice.AUTO.value, ""):
            self.settings.device = InferenceDevice.CUDA.value
            self.settings_manager.save()
            self.queue_manager.device = self.settings.device

    def _pick_default_model_id(self) -> str:
        all_models = self.model_manager.get_all_models()
        installed = next((m.id for m in all_models if m.installed), None)
        if installed:
            return installed
        for preferred in ("roformer-model-bs-roformer-sw-by-jarredou", "demucs.htdemucs"):
            spec = self.model_manager.get_model_spec(preferred)
            if spec is not None:
                return spec.id
        return all_models[0].id if all_models else ""

    def pump(self) -> None:
        """Delivers queue & mixer telemetry callbacks; call periodically from the UI event pump thread."""
        self.queue_manager.process_ui_events()
        self.mixer.pump()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.cancel_verify()
        self.addons.close()
        self.bench.close()
        self.lab.close()
        self.mixer.close()
        self.downloads.close(wait=False)
        self.queue_manager.stop()

    # ------------------------------------------------------------------
    # Mastering add-ons
    # ------------------------------------------------------------------

    def list_addons(self) -> dict[str, Any]:
        return self.addons.list_addons()

    def install_addon(self, addon_id: str) -> dict[str, Any]:
        if bool(self.settings.offline_mode):
            raise ControllerError("OFFLINE", "Offline mode is on: add-ons cannot be downloaded")
        try:
            return self.addons.install(str(addon_id))
        except AddonError as exc:
            raise ControllerError(exc.code, str(exc)) from exc

    def cancel_addon_install(self) -> dict[str, Any]:
        return self.addons.cancel_install()

    def uninstall_addon(self, addon_id: str) -> dict[str, Any]:
        try:
            return self.addons.uninstall(str(addon_id))
        except AddonError as exc:
            raise ControllerError(exc.code, str(exc)) from exc
        except OSError as exc:
            raise ControllerError("UNINSTALL_FAILED", str(exc)) from exc

    # ------------------------------------------------------------------
    # State snapshots
    # ------------------------------------------------------------------

    def translations(self) -> dict[str, Any]:
        return asdict(get_translations())

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            s = self.settings
            spec = self._selected_spec()
            return {
                "worker": self.worker_state,
                "boot_message": self.boot_message,
                "language": s.language,
                "languages": [{"code": k, "label": v} for k, v in LANGUAGE_DISPLAY_NAMES.items()],
                "hardware": {
                    "cuda": self.hardware.cuda_available,
                    "gpu": self.hardware.gpu_name,
                    "vram_gb": round(float(self.hardware.vram_gb), 1),
                    "label": self.hardware.get_display_string(),
                },
                "settings": {
                    "input_folder": s.input_folder,
                    "output_folder": s.output_folder,
                    "effective_output": self.effective_output_dir(),
                    "device": s.device,
                    "vram_limit": s.vram_limit,
                    "chunk_size_preset": s.chunk_size_preset,
                    "overlap": s.overlap,
                    "tta": s.tta,
                    "batch_size": s.batch_size,
                    "export_format": s.export_format,
                    "sample_rate_mode": s.sample_rate_mode,
                    "conflict_policy": s.conflict_policy,
                    "clipping_policy": s.clipping_policy,
                    "offline_mode": s.offline_mode,
                    "precision": s.precision,
                    "download_mirror": s.download_mirror,
                },
                "choices": {
                    "device": list(_ENUM_SETTINGS["device"]),
                    "export_format": list(_ENUM_SETTINGS["export_format"]),
                    "sample_rate_mode": list(_ENUM_SETTINGS["sample_rate_mode"]),
                    "conflict_policy": list(_ENUM_SETTINGS["conflict_policy"]),
                    "clipping_policy": list(_ENUM_SETTINGS["clipping_policy"]),
                    "download_mirror": list(_ENUM_SETTINGS["download_mirror"]),
                    "chunk_size_preset": [{"key": p.key, "label": p.label} for p in CHUNK_PRESETS],
                    "precision": list(self._allowed_precisions(spec)),
                },
                "model": self._model_card(spec),
                "queue": self.queue_snapshot(),
                "downloads": self.downloads_snapshot(),
                "mixer": self.mixer.state(),
                "lab": self.lab.state(),
                "bench": self.bench.state(),
            }

    def queue_snapshot(self) -> dict[str, Any]:
        jobs = list(self.queue_manager.jobs)
        counts = {
            "pending": sum(1 for j in jobs if j.status == JobStatus.PENDING),
            "done": sum(1 for j in jobs if j.status == JobStatus.FINISHED),
            "failed": sum(1 for j in jobs if j.status == JobStatus.FAILED),
        }
        return {
            "running": self.queue_manager.is_running,
            "preparing": self.queue_manager.has_pending_preparations(),
            "counts": counts,
            "jobs": [job_to_dict(j) for j in jobs],
        }

    def downloads_snapshot(self) -> dict[str, Any]:
        active = self.downloads.active
        return {
            "active": active,
            "fraction": self._download_progress.get(active or "", 0.0),
            "pending": list(self.downloads.pending()),
        }

    def _model_card(self, spec: ModelSpec | None) -> dict[str, Any] | None:
        if spec is None:
            return None
        meta = self.model_manager.get_model(spec.id)
        effective = self._effective_options(spec)
        defaults: dict[str, int | float | bool | str | None] = {k: f.default for k, f in spec.parameter_schema.items()}
        values = apply_option_overrides(spec, defaults, self._saved_overrides(spec))
        params: list[dict[str, Any]] = []
        for key in extra_param_keys(spec):
            fs = spec.parameter_schema[key]
            raw_val = values.get(key, fs.default)
            val: int | float | bool | str | None = (
                raw_val if raw_val is None or isinstance(raw_val, (int, float, bool, str)) else str(raw_val)
            )
            params.append(
                {
                    "key": key,
                    "type": fs.type,
                    "value": val,
                    "text": format_value(fs, val) if not isinstance(val, bool) else "",
                    "min": fs.min,
                    "max": fs.max,
                    "enum": list(fs.enum) if fs.enum is not None else None,
                    "nullable": fs.nullable,
                    "label": self._param_label(key),
                }
            )
        export_stems, derived = resolve_export_selection(
            spec,
            self.settings.export_stems_by_model.get(spec.id),
            self.settings.derived_outputs_by_model.get(spec.id),
        )
        enabled_derived = (
            [d.name for d in spec.derived_outputs if d.default_enabled] if derived is None else list(derived)
        )
        schema = spec.parameter_schema
        return {
            "id": spec.id,
            "name": meta.name if meta is not None else spec.name,
            "architecture": spec.architecture,
            "backend": spec.backend_id,
            "category": meta.category if meta is not None else "",
            "installed": bool(meta.installed) if meta is not None else False,
            "stems": list(spec.stems),
            "export_stems": list(spec.stems if export_stems is None else export_stems),
            "derived": [{"name": d.name, "enabled": d.name in enabled_derived} for d in spec.derived_outputs],
            "presets": [{"id": p.id, "label": p.label} for p in spec.presets],
            "active_preset": matching_preset_id(spec, effective),
            "params": params,
            "common": {
                "chunk": "chunk_preset" in schema,
                "overlap": "roformer_overlap" in schema,
                "batch": "batch_size" in schema,
                "tta": "tta" in schema,
            },
            "vram_estimate_gb": meta.estimated_min_vram_gb if meta is not None else None,
            "tags": list(meta.recommended_tags) if meta is not None else [],
        }

    @staticmethod
    def _param_label(key: str) -> str:
        text = getattr(get_translations().settings, f"param_{key}", None)
        return text if isinstance(text, str) else key.replace("_", " ").capitalize()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def update_settings(self, patch: Mapping[str, object]) -> dict[str, Any]:
        """Validates and applies a partial settings update; unknown keys are rejected."""
        with self._lock:
            s = self.settings
            for key, raw in patch.items():
                if key in _ENUM_SETTINGS:
                    if not isinstance(raw, str) or raw not in _ENUM_SETTINGS[key]:
                        raise ControllerError("INVALID_SETTING", f"Invalid value for {key}: {raw!r}")
                    setattr(s, key, raw)
                elif key in _BOOL_SETTINGS:
                    if not isinstance(raw, bool):
                        raise ControllerError("INVALID_SETTING", f"{key} must be true/false")
                    setattr(s, key, raw)
                elif key in _INT_SETTINGS:
                    lo, hi = _INT_SETTINGS[key]
                    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                        raise ControllerError("INVALID_SETTING", f"{key} must be a number")
                    setattr(s, key, max(lo, min(hi, int(raw))))
                elif key in _FLOAT_SETTINGS:
                    lo, hi = _FLOAT_SETTINGS[key]
                    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                        raise ControllerError("INVALID_SETTING", f"{key} must be a number")
                    setattr(s, key, max(lo, min(hi, float(raw))))
                elif key in _PATH_SETTINGS:
                    if not isinstance(raw, str):
                        raise ControllerError("INVALID_SETTING", f"{key} must be a path")
                    setattr(s, key, raw.strip())
                else:
                    raise ControllerError("UNKNOWN_SETTING", f"Unknown setting: {key}")
            if "chunk_size_preset" in patch:
                s.chunk_size_preset = get_chunk_preset_key(s.chunk_size_preset)
            if "language" in patch:
                set_current_language(s.language)
            if "download_mirror" in patch:
                self.model_manager.set_mirror_preference(s.download_mirror)
            self.settings_manager.save()
            self.queue_manager.settings = s
            self.queue_manager.device = s.device
            return self.get_state()

    # ------------------------------------------------------------------
    # Model, presets, parameters, export
    # ------------------------------------------------------------------

    def _selected_spec(self) -> ModelSpec | None:
        mid = self.settings.selected_model
        return self.model_manager.get_model_spec(mid) if mid else None

    def _require_spec(self) -> ModelSpec:
        spec = self._selected_spec()
        if spec is None:
            raise ControllerError("NO_MODEL", get_translations().model.err_no_model_selected)
        return spec

    def _saved_overrides(self, spec: ModelSpec) -> dict[str, int | float | bool | str | None]:
        return dict(self.settings.arch_overrides.get(spec.architecture, {}))

    def _effective_options(self, spec: ModelSpec) -> dict[str, object]:
        return build_raw_options_for_spec(
            spec,
            chunk_size_preset=self.settings.chunk_size_preset,
            overlap=int(self.settings.overlap),
            tta=bool(self.settings.tta),
            batch_size=int(self.settings.batch_size),
            overrides=self._saved_overrides(spec),
        )

    def _allowed_precisions(self, spec: ModelSpec | None) -> tuple[str, ...]:
        if spec is None:
            return ("auto",)
        return allowed_precisions(spec.backend_id, self.settings.device, cuda_available=self.hardware.cuda_available)

    def _measured_vram_for(self, model_id: str) -> float | None:
        spec = self.model_manager.get_model_spec(model_id)
        gpu = self.hardware.gpu_name if self.hardware.cuda_available else None
        return self.benchmark_store.measured_vram_gb(
            model_id,
            spec_digest=spec.spec_digest() if spec is not None else None,
            gpu_name=gpu if gpu and gpu != "Unknown" else None,
        )

    def select_model(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            spec = self.model_manager.get_model_spec(model_id)
            if spec is None:
                raise ControllerError("UNKNOWN_MODEL", f"Unknown model: {model_id}")
            self.settings.selected_model = spec.id
            self.settings_manager.push_recent(spec.id)
            self.settings_manager.save()
            return self.get_state()

    def apply_preset(self, preset_id: str) -> dict[str, Any]:
        with self._lock:
            spec = self._require_spec()
            preset = next((p for p in spec.presets if p.id == preset_id), None)
            if preset is None:
                raise ControllerError("UNKNOWN_PRESET", f"Unknown preset: {preset_id}")
            s = self.settings
            opts = preset.options
            if "chunk_preset" in opts:
                token = str(opts["chunk_preset"]).lower()
                s.chunk_size_preset = next((p.key for p in CHUNK_PRESETS if p.key.lower() == token), "Auto")
            if isinstance(opts.get("roformer_overlap"), int):
                s.overlap = int(opts["roformer_overlap"])  # pyright: ignore[reportArgumentType]
            if isinstance(opts.get("batch_size"), int):
                s.batch_size = int(opts["batch_size"])  # pyright: ignore[reportArgumentType]
            if "tta" in opts:
                s.tta = bool(opts["tta"])
            extra = {k: v for k, v in opts.items() if k not in COMMON_CONTROL_KEYS and k in spec.parameter_schema}
            if extra:
                merged = {**self._saved_overrides(spec), **extra}
                self._store_overrides(spec, merged)
            self.settings_manager.save()
            return self.get_state()

    def _store_overrides(self, spec: ModelSpec, values: Mapping[str, int | float | bool | str | None]) -> None:
        compact = compact_overrides(spec, values)
        if compact:
            self.settings.arch_overrides[spec.architecture] = compact
        else:
            _ = self.settings.arch_overrides.pop(spec.architecture, None)

    def set_param(self, key: str, value: object) -> dict[str, Any]:
        """Sets one architecture-specific parameter; value may be UI text or a bool."""
        with self._lock:
            spec = self._require_spec()
            fs = spec.parameter_schema.get(key)
            if fs is None or key in COMMON_CONTROL_KEYS:
                raise ControllerError("UNKNOWN_PARAM", f"Unknown parameter: {key}")
            try:
                parsed = fs.validate_value(value, key) if isinstance(value, bool) else parse_option_text(fs, str(value))
            except ContractValidationError as exc:
                raise ControllerError(
                    "INVALID_PARAM",
                    get_translations().settings.invalid_param_fmt.format(
                        name=self._param_label(key), error=exc.message
                    ),
                ) from exc
            merged = {**self._saved_overrides(spec), key: parsed}
            self._store_overrides(spec, merged)
            self.settings_manager.save()
            return self.get_state()

    def reset_params(self) -> dict[str, Any]:
        with self._lock:
            spec = self._require_spec()
            _ = self.settings.arch_overrides.pop(spec.architecture, None)
            self.settings_manager.save()
            return self.get_state()

    def set_export(self, stems: list[str], derived: list[str]) -> dict[str, Any]:
        with self._lock:
            spec = self._require_spec()
            stems_clean = [x for x in spec.stems if x in set(stems)]
            derived_clean = [d.name for d in spec.derived_outputs if d.name in set(derived)]
            if not stems_clean and not derived_clean:
                raise ControllerError("EMPTY_EXPORT", get_translations().settings.export_nothing_selected)
            if tuple(stems_clean) == spec.stems:
                _ = self.settings.export_stems_by_model.pop(spec.id, None)
            else:
                self.settings.export_stems_by_model[spec.id] = stems_clean
            default_derived = [d.name for d in spec.derived_outputs if d.default_enabled]
            if derived_clean == default_derived:
                _ = self.settings.derived_outputs_by_model.pop(spec.id, None)
            else:
                self.settings.derived_outputs_by_model[spec.id] = derived_clean
            self.settings_manager.save()
            return self.get_state()

    # ------------------------------------------------------------------
    # Models catalog
    # ------------------------------------------------------------------

    def list_models(self) -> dict[str, Any]:
        favorites = set(self.settings.favorite_models)
        active = self.downloads.active
        pending = set(self.downloads.pending())
        items: list[dict[str, Any]] = []
        for m in self.model_manager.get_all_models():
            dl = "active" if m.id == active else ("queued" if m.id in pending else "")
            items.append(
                {
                    "id": m.id,
                    "name": m.name,
                    "architecture": m.architecture,
                    "category": m.category,
                    "stems": list(m.stems),
                    "installed": m.installed,
                    "size_mb": round(m.size_bytes / 1_048_576) if m.size_bytes else 0,
                    "source": m.source,
                    "storage_location": m.storage_location,
                    "managed_mb": round(m.managed_bytes / 1_048_576, 1) if m.managed_bytes else 0,
                    "can_delete": bool(m.source != ModelSource.LOCAL and m.managed_bytes > 0),
                    "favorite": m.id in favorites,
                    "recommended": list(m.recommended_tags),
                    "vram_gb": m.estimated_min_vram_gb,
                    "author": m.author,
                    "notes": m.notes,
                    "description": m.description,
                    "download": dl,
                }
            )
        return {
            "models": items,
            "selected": self.settings.selected_model,
            "cache_mb": round(self.model_manager.get_managed_cache_bytes() / 1_048_576, 1),
            "local_architectures": list(LOCAL_ARCHITECTURES),
        }

    def _busy_model_ids(self) -> set[str]:
        busy = {j.model_id for j in self.queue_manager.jobs if j.status in (JobStatus.PROCESSING, JobStatus.PENDING)}
        if self.downloads.active:
            busy.add(self.downloads.active)
        busy.update(self.downloads.pending())
        return busy

    def _verify_target(self, model_id: str) -> ModelMetadata:
        meta = self.model_manager.get_model(model_id)
        if meta is None:
            raise ControllerError("UNKNOWN_MODEL", f"Unknown model id: {model_id!r}")
        if meta.id in self._busy_model_ids():
            raise ControllerError("BUSY", f"Model {meta.name} is currently downloading or queued")
        return meta

    def verify_model(
        self,
        model_id: str,
        *,
        progress_cb: Callable[[str, float, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Blocking integrity check (full SHA-256); the UI uses ``start_verify`` instead."""
        meta = self._verify_target(model_id)
        try:
            report = self.model_manager.verify_model_integrity(meta.id, progress_cb=progress_cb, cancel_event=cancel_event)
        except ArtifactError as exc:
            raise ControllerError(exc.code, exc.message) from exc
        mt = get_translations().model_dialog
        message = _format_integrity_report(mt, meta.name, report)
        damaged = report.status in (IntegrityStatus.CORRUPTED, IntegrityStatus.PARTIAL)
        spec = self.model_manager.get_model_spec(meta.id)
        can_redownload = bool(
            damaged
            and spec is not None
            and spec.source != ModelSource.LOCAL
            and report.location == "managed"
            and not self.settings.offline_mode
        )
        self._emit("state", self.get_state())
        return {
            "model_id": meta.id,
            "status": report.status.value,
            "ok": report.status in (IntegrityStatus.OK, IntegrityStatus.UNVERIFIABLE),
            "damaged": damaged,
            "can_redownload": can_redownload,
            "message": message,
            "catalog": self.list_models(),
        }

    def verify_status(self) -> dict[str, Any]:
        return {"model_id": self._verify_model_id}

    def start_verify(self, model_id: str) -> dict[str, Any]:
        """Starts a background integrity check; progress and the result arrive as ``verify`` events."""
        with self._verify_lock:
            if self._verify_model_id is not None:
                raise ControllerError("BUSY", "Another integrity check is already running")
            meta = self._verify_target(model_id)
            cancel = threading.Event()
            self._verify_cancel = cancel
            self._verify_model_id = meta.id
        last_emit = [0.0]

        def _progress(_stage: str, pct: float, detail: str) -> None:
            now = time.monotonic()
            if now - last_emit[0] < 0.1 and pct < 1.0:
                return
            last_emit[0] = now
            self._emit(
                "verify",
                {"kind": "progress", "model_id": meta.id, "fraction": round(max(0.0, min(1.0, pct)), 4), "detail": detail},
            )

        def _run() -> None:
            payload: dict[str, Any] = {"kind": "done", "model_id": meta.id, "name": meta.name}
            try:
                payload["result"] = self.verify_model(meta.id, progress_cb=_progress, cancel_event=cancel)
            except ControllerError as exc:
                if exc.code == "VERIFY_CANCELLED":
                    payload["cancelled"] = True
                    payload["message"] = get_translations().model_dialog.verify_cancelled
                else:
                    payload["error"] = exc.message
            except Exception as exc:
                logger.exception("Integrity check failed")
                payload["error"] = str(exc) or exc.__class__.__name__
            finally:
                with self._verify_lock:
                    self._verify_cancel = None
                    self._verify_model_id = None
            self._emit("verify", payload)

        self._emit("verify", {"kind": "started", "model_id": meta.id, "fraction": 0.0, "detail": ""})
        threading.Thread(target=_run, name="webui-verify", daemon=True).start()
        return {"model_id": meta.id}

    def cancel_verify(self) -> None:
        with self._verify_lock:
            if self._verify_cancel is not None:
                self._verify_cancel.set()

    def redownload_model(self, model_id: str) -> dict[str, Any]:
        """Deletes damaged managed files and queues the model for download again."""
        info = self.model_manager.get_model_hub_info(model_id)
        if info is None:
            raise ControllerError("UNKNOWN_MODEL", f"Unknown model id: {model_id!r}")
        if info.spec.source == ModelSource.LOCAL:
            raise ControllerError("INVALID_TARGET", "Local models cannot be downloaded again")
        if self.settings.offline_mode:
            raise ControllerError("OFFLINE", get_translations().model_dialog.status_offline_no_download)
        if info.spec.id in self._busy_model_ids() or self._verify_model_id == info.spec.id:
            raise ControllerError("BUSY", f"Model {info.metadata.name} is currently downloading or queued")
        try:
            _ = self.model_manager.delete_model_cache(info.spec.id)
            _ = self.downloads.enqueue([info.spec.id])
        except ArtifactError as exc:
            raise ControllerError(exc.code, exc.message) from exc
        self._emit("state", self.get_state())
        return {"model_id": info.spec.id, "catalog": self.list_models()}

    def update_local_model(self, model_id: str, name: str, description: str) -> dict[str, Any]:
        """Renames / re-describes a local model (overlay only; spec_digest and cached outputs stay valid)."""
        clean_name = " ".join(str(name).split())
        if not clean_name:
            raise ControllerError("INVALID_NAME", get_translations().web.err_name_required)
        if len(clean_name) > 120:
            raise ControllerError("INVALID_NAME", "Name is too long (max 120 characters)")
        clean_desc = str(description).strip()[:2000]
        resolved = self.model_manager.resolve_model_id(model_id)
        if not self.model_manager.update_local_model_details(resolved, display_name=clean_name, description=clean_desc):
            raise ControllerError("INVALID_TARGET", f"Not an editable local model: {model_id!r}")
        self._emit("state", self.get_state())
        return {"model_id": resolved, "catalog": self.list_models()}

    def delete_model_cache(self, model_id: str) -> dict[str, Any]:
        info = self.model_manager.get_model_hub_info(model_id)
        if info is None:
            raise ControllerError("UNKNOWN_MODEL", f"Unknown model id: {model_id!r}")
        if info.spec.id in self._busy_model_ids():
            raise ControllerError("BUSY", f"Model {info.metadata.name} is currently downloading or queued")
        if info.spec.source == ModelSource.LOCAL or info.managed_bytes <= 0:
            raise ControllerError("INVALID_TARGET", "No managed cache to delete for this model")
        freed = self.model_manager.delete_model_cache(info.spec.id)
        self._emit("state", self.get_state())
        return {
            "model_id": info.spec.id,
            "freed_mb": round(freed / 1_048_576, 1),
            "catalog": self.list_models(),
        }

    def autofill_local_config(self, weights_path: str) -> dict[str, Any]:
        raw = str(weights_path).strip()
        p = Path(raw)
        if not raw or not p.is_file():
            raise ControllerError("FILE_NOT_FOUND", f"Weights file not found: {raw}")
        sib = find_sibling_config(p)
        return {
            "weights_path": str(p),
            "suggested_name": p.stem,
            "config_path": str(sib) if sib is not None else "",
        }

    def match_pymss_config(self, architecture: str, weights_path: str) -> dict[str, Any]:
        if self.settings.offline_mode:
            raise ControllerError("OFFLINE", get_translations().local_import.match_offline)
        raw = str(weights_path).strip()
        if not raw or not Path(raw).is_file():
            raise ControllerError("FILE_NOT_FOUND", get_translations().local_import.match_need_weights)
        match = self.model_manager.match_pymss_config(architecture.strip(), Path(raw))
        return {
            "matched": match is not None,
            "config_path": str(match.config_path) if match is not None else "",
            "source_model_name": match.source_model_name if match is not None else "",
        }

    def import_local_model(
        self,
        *,
        name: str,
        architecture: str,
        weights_path: str,
        config_path: str | None = None,
        storage_policy: str = "copy",
    ) -> dict[str, Any]:
        w_raw = str(weights_path).strip()
        if not w_raw or not Path(w_raw).is_file():
            raise ControllerError("FILE_NOT_FOUND", get_translations().local_import.err_no_weights)
        policy: LocalStoragePolicy = "reference" if str(storage_policy).strip() == "reference" else "copy"
        c_raw = str(config_path or "").strip()
        try:
            spec = self.model_manager.import_local_model(
                name=name.strip() or Path(w_raw).stem,
                architecture=architecture.strip(),
                weights_path=Path(w_raw),
                config_path=Path(c_raw) if c_raw else None,
                storage_policy=policy,
            )
        except LocalImportError as exc:
            raise ControllerError(exc.code, exc.message) from exc
        except Exception as exc:
            raise ControllerError("LOCAL_IMPORT_FAILED", str(exc)) from exc
        self._emit("state", self.get_state())
        return {"model_id": spec.id, "catalog": self.list_models()}

    def remove_local_model(self, model_id: str) -> dict[str, Any]:
        resolved = self.model_manager.resolve_model_id(model_id)
        if resolved in self._busy_model_ids():
            raise ControllerError("BUSY", "Cannot remove a local model while it is active in the queue")
        removed = self.model_manager.remove_local_model(resolved)
        if not removed:
            raise ControllerError("INVALID_TARGET", f"Not a removable local model: {model_id!r}")
        if self.settings.selected_model == resolved:
            fallback = self._pick_default_model_id()
            if fallback:
                self.settings.selected_model = fallback
                self.settings_manager.save()
        self._emit("state", self.get_state())
        return {"model_id": resolved, "catalog": self.list_models()}

    def cleanup_storage(self, mode: str = "all") -> dict[str, Any]:
        freed = 0
        if mode in ("all", "partials"):
            before = self.model_manager.get_partial_download_bytes()
            _ = self.model_manager.cleanup_partial_downloads()
            freed += max(0, before - self.model_manager.get_partial_download_bytes())
        if mode in ("all", "orphans"):
            orphans = self.model_manager.find_orphan_caches()
            if orphans:
                freed += self.model_manager.delete_orphan_caches(orphans)
        self._emit("state", self.get_state())
        return {"freed_mb": round(freed / 1_048_576, 1), "catalog": self.list_models()}

    def open_app_data_dir(self) -> None:
        self.open_path(str(get_app_data_dir()))

    def toggle_favorite(self, model_id: str) -> bool:
        with self._lock:
            fav = self.settings_manager.toggle_favorite(model_id)
            self.settings_manager.save()
            return fav

    def download_models(self, model_ids: list[str]) -> dict[str, Any]:
        if self.settings.offline_mode:
            raise ControllerError("OFFLINE", get_translations().model_dialog.status_offline_no_download)
        try:
            _ = self.downloads.enqueue(model_ids)
        except Exception as exc:
            raise ControllerError("DOWNLOAD_REJECTED", str(exc)) from exc
        return self.downloads_snapshot()

    def cancel_download(self, model_id: str) -> None:
        _ = self.downloads.cancel(model_id)

    def _on_download_event(self, ev: DownloadEvent) -> None:
        if ev.kind == "progress":
            self._download_progress[ev.model_id] = ev.fraction
        elif ev.kind in ("done", "idle"):
            _ = self._download_progress.pop(ev.model_id, None)
        if ev.kind == "done" and ev.outcome == "ok":
            with contextlib.suppress(Exception):
                self.model_manager.refresh_installed_status(verify_sha256=False)
        self._emit(
            "download",
            {
                "kind": ev.kind,
                "model_id": ev.model_id,
                "fraction": round(ev.fraction, 4),
                "detail": ev.detail,
                "outcome": ev.outcome,
                "error": ev.error,
                "snapshot": self.downloads_snapshot(),
            },
        )

    # ------------------------------------------------------------------
    # Queue
    # ------------------------------------------------------------------

    def effective_output_dir(self) -> str:
        s = self.settings
        if s.output_folder and Path(s.output_folder).exists():
            return s.output_folder
        if s.input_folder and Path(s.input_folder).exists():
            return str(Path(s.input_folder) / "separated")
        return str(Path.home() / "Music" / "separated")

    def _enqueue_file(self, input_file: str, base_out: str) -> None:
        spec = self._require_spec()
        s = self.settings
        export_stems, derived = resolve_export_selection(
            spec, s.export_stems_by_model.get(spec.id), s.derived_outputs_by_model.get(spec.id)
        )
        try:
            dev_enum = InferenceDevice(s.device)
        except ValueError:
            dev_enum = InferenceDevice.AUTO
        try:
            fmt_enum = AudioExportFormat(s.export_format)
        except ValueError:
            fmt_enum = AudioExportFormat.WAV_32_FLOAT
        try:
            sr_enum = SampleRateMode(s.sample_rate_mode)
        except ValueError:
            sr_enum = SampleRateMode.MODEL_NATIVE
        try:
            conflict_enum = ConflictPolicy(s.conflict_policy)
        except ValueError:
            conflict_enum = ConflictPolicy.NEW_RUN_DIR
        try:
            clipping_enum = ClippingPolicy(s.clipping_policy)
        except ValueError:
            clipping_enum = ClippingPolicy.WARN_ONLY
        _ = self.queue_manager.enqueue_async(
            input_file=input_file,
            model_spec=spec,
            raw_options=self._effective_options(spec),
            device_policy=DevicePolicy(
                requested_device=dev_enum,
                vram_limit_gb=max(0.0, float(s.vram_limit)),
                precision=coerce_precision(s.precision, self._allowed_precisions(spec)),
            ),
            artifact_policy=ArtifactPolicy(offline_mode=bool(s.offline_mode)),
            export_policy=ExportPolicy(
                format=fmt_enum,
                sample_rate_mode=sr_enum,
                conflict_policy=conflict_enum,
                clipping_policy=clipping_enum,
            ),
            base_output_dir=base_out,
            derived_outputs_enabled=derived,
            export_stems=export_stems,
        )

    @staticmethod
    def collect_audio_files(paths: Iterable[str]) -> list[str]:
        out: list[str] = []
        for p in paths:
            path_obj = Path(p)
            if path_obj.is_dir():
                out.extend(scan_audio_files(str(path_obj)))
            elif path_obj.is_file() and path_obj.suffix.lower() in SUPPORTED_EXTENSIONS:
                out.append(str(path_obj))
        return out

    def add_paths(self, paths: list[str]) -> dict[str, Any]:
        """Queues audio files / folders (dedup against tracked files, skips files inside the output dir)."""
        with self._lock:
            _ = self._require_spec()
            files = self.collect_audio_files(paths)
            out_d = self.effective_output_dir()
            out_path = Path(out_d).resolve()
            existing = self.queue_manager.tracked_input_files()
            added = 0
            for f in files:
                with contextlib.suppress(ValueError, OSError):
                    if Path(f).resolve().is_relative_to(out_path):
                        continue
                if f in existing:
                    continue
                self._enqueue_file(f, out_d)
                existing.add(f)
                added += 1
            return {"added": added, "found": len(files)}

    def set_input_folder(self, folder: str, *, scan: bool = True) -> dict[str, Any]:
        with self._lock:
            self.settings.input_folder = folder
            self.settings_manager.save()
        if scan and folder and Path(folder).is_dir():
            _ = self.add_paths([folder])
        return self.get_state()

    def start(self) -> dict[str, Any]:
        with self._lock:
            qm = self.queue_manager
            if qm.is_running:
                return self.queue_snapshot()
            has_pending = any(j.status == JobStatus.PENDING for j in qm.jobs) or qm.has_pending_preparations()
            if not has_pending and self.settings.input_folder and Path(self.settings.input_folder).is_dir():
                _ = self.add_paths([self.settings.input_folder])
                has_pending = any(j.status == JobStatus.PENDING for j in qm.jobs) or qm.has_pending_preparations()
            if not has_pending:
                raise ControllerError("EMPTY_QUEUE", get_translations().queue.empty_hint)
            qm.start_processing()
            return self.queue_snapshot()

    def stop(self) -> dict[str, Any]:
        self.queue_manager.cancel_all()
        return self.queue_snapshot()

    def clear_finished(self) -> dict[str, Any]:
        self.queue_manager.clear_finished_jobs()
        return self.queue_snapshot()

    def clear_all(self) -> dict[str, Any]:
        if self.queue_manager.is_running:
            self.queue_manager.cancel_all()
        self.queue_manager.clear_jobs()
        return self.queue_snapshot()

    def remove_job(self, job_id: str) -> dict[str, Any]:
        self.queue_manager.remove_job(job_id)
        return self.queue_snapshot()

    def _job(self, job_id: str) -> Job:
        job = next((j for j in self.queue_manager.jobs if j.id == job_id), None)
        if job is None:
            raise ControllerError("UNKNOWN_JOB", f"Unknown job: {job_id}")
        return job

    def prioritize_job(self, job_id: str) -> dict[str, Any]:
        """Moves a pending job to the front of the pending part of the queue."""
        job = self._job(job_id)
        if job.status != JobStatus.PENDING:
            raise ControllerError("INVALID_JOB_STATE", "Only pending jobs can be moved up")
        self.queue_manager.prioritize_job(job_id)
        return self.queue_snapshot()

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Stops the job that is processing now; the rest of the queue continues."""
        job = self._job(job_id)
        current = self.queue_manager.current_job
        if job.status != JobStatus.PROCESSING or current is None or current.id != job_id:
            raise ControllerError("INVALID_JOB_STATE", "Only the job that is processing now can be stopped")
        self.queue_manager.cancel_current()
        return self.queue_snapshot()

    def open_job_input(self, job_id: str) -> None:
        path = Path(self._job(job_id).input_file)
        if not path.is_file():
            raise ControllerError("NOT_FOUND", f"Not found: {path}")
        self.open_path(str(path))

    def reveal_job_input(self, job_id: str) -> None:
        """Opens Explorer with the job's input file selected."""
        path = Path(self._job(job_id).input_file)
        if not path.exists():
            raise ControllerError("NOT_FOUND", f"Not found: {path}")
        if sys.platform == "win32":
            _ = subprocess.run(
                ["explorer", f"/select,{path}"],
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            self.open_path(str(path.parent))

    def open_job_output(self, job_id: str) -> None:
        job = self._job(job_id)
        out = job.result.output_dir if job.result is not None else job.output_dir
        self.open_path(out)

    def _on_job_updated(self, job: Job) -> None:
        self._emit("job", {"job": job_to_dict(job), "queue": self.queue_snapshot()})

    @staticmethod
    def open_path(path: str) -> None:
        p = Path(path)
        target = p if p.exists() else p.parent
        if not target.exists():
            raise ControllerError("NOT_FOUND", f"Not found: {path}")
        if sys.platform == "win32":
            os.startfile(str(target))  # type: ignore[attr-defined]
        else:
            import subprocess

            _ = subprocess.Popen(["xdg-open" if sys.platform != "darwin" else "open", str(target)])
