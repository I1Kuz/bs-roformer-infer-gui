import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import final

from app.core.logging import get_logger
from app.core.paths import get_python_exe, get_src_dir
from app.inference.adapters.base import ProgressCallback, ResolvedArtifacts
from app.inference.artifacts import (
    ArtifactError,
    ArtifactStore,
    IntegrityReport,
    IntegrityStatus,
    OrphanCacheEntry,
    StorageLocation,
)
from app.inference.contracts import ReadyEventPayload
from app.models.catalog import load_builtin_catalog
from app.models.catalog.pymss_catalog import load_pymss_catalog_full
from app.models.contracts import BackendState, DeviceCompatibility, ModelSource, ModelSpec, WeightsState
from app.models.local_store import LocalModelStore, LocalStoragePolicy
from app.models.overlay import (
    VRAM_ESTIMATE_BASIS,
    ModelOverlay,
    UserOverlayStore,
    VramSource,
    estimate_min_vram_gb,
    load_recommended,
)

logger = get_logger(__name__)

_UNPROBED_DETAIL = "Runtime backend availability has not been probed yet"


@dataclass(slots=True)
class ModelMetadata:
    id: str
    name: str
    category: str
    stems: list[str]
    checkpoint: str
    installed: bool = False
    architecture: str = ""
    backend_id: str = ""
    size_bytes: int = 0
    source: str = ModelSource.BUILTIN.value
    storage_location: StorageLocation = "none"
    managed_bytes: int = 0
    author: str = ""
    publish_date: str = ""
    notes: str = ""
    description: str = ""
    recommended_tags: list[str] = field(default_factory=list)
    estimated_min_vram_gb: float | None = None


@dataclass(frozen=True, slots=True)
class ConfigMatch:
    config_path: Path
    source_model_id: str
    source_model_name: str


@dataclass(frozen=True, slots=True)
class VramRequirement:
    required_gb: float | None
    source: VramSource | None
    available_gb: float
    basis: str = ""


@dataclass(frozen=True, slots=True)
class ModelHubInfo:
    spec: ModelSpec
    metadata: ModelMetadata
    weights_state: WeightsState
    storage_location: StorageLocation
    managed_bytes: int
    legacy_path: Path | None
    backend_state: BackendState
    backend_detail: str | None
    device_compatibility: DeviceCompatibility
    device_detail: str | None
    overlay: ModelOverlay = field(default_factory=ModelOverlay)
    vram: VramRequirement = field(default_factory=lambda: VramRequirement(None, None, 0.0))


def effective_vram_gb(vram_gb: float, vram_limit_gb: float = 0.0) -> float:
    """User VRAM limit caps physical VRAM; 0 or a limit above physical means 'no limit'."""
    if vram_limit_gb > 0.0 and (vram_gb <= 0.0 or vram_limit_gb < vram_gb):
        return vram_limit_gb
    return max(0.0, vram_gb)


def resolve_vram_requirement(
    spec: ModelSpec,
    *,
    vram_gb: float,
    vram_limit_gb: float = 0.0,
    estimated_min_vram_gb: float | None = None,
    measured_min_vram_gb: float | None = None,
) -> VramRequirement:
    """Priority: measured on this GPU (benchmark) > spec-declared measured value > catalog estimate."""
    available = effective_vram_gb(vram_gb, vram_limit_gb)
    if measured_min_vram_gb is not None:
        return VramRequirement(measured_min_vram_gb, "measured", available)
    if spec.device_support.measured_min_vram_gb is not None:
        return VramRequirement(spec.device_support.measured_min_vram_gb, "measured", available)
    if estimated_min_vram_gb is not None:
        return VramRequirement(estimated_min_vram_gb, "estimate", available, VRAM_ESTIMATE_BASIS)
    return VramRequirement(None, None, available)


def compute_device_compatibility(
    spec: ModelSpec,
    *,
    cuda_available: bool,
    vram_gb: float,
    vram_limit_gb: float = 0.0,
    estimated_min_vram_gb: float | None = None,
    measured_min_vram_gb: float | None = None,
) -> tuple[DeviceCompatibility, str | None]:
    ds = spec.device_support
    if not ds.supports_cuda and not ds.supports_cpu:
        return DeviceCompatibility.INCOMPATIBLE, "No supported compute device declared"
    if not cuda_available:
        if ds.supports_cpu:
            return DeviceCompatibility.CPU_ONLY, None
        return DeviceCompatibility.INCOMPATIBLE, "CUDA GPU required"
    if ds.supports_cuda:
        req = resolve_vram_requirement(
            spec,
            vram_gb=vram_gb,
            vram_limit_gb=vram_limit_gb,
            estimated_min_vram_gb=estimated_min_vram_gb,
            measured_min_vram_gb=measured_min_vram_gb,
        )
        if req.required_gb is not None and req.available_gb > 0.0 and req.available_gb < req.required_gb:
            kind = "estimated" if req.source == "estimate" else "measured"
            return (
                DeviceCompatibility.INSUFFICIENT_VRAM_WARNING,
                f"{req.available_gb:.1f} / {req.required_gb:.1f} GB VRAM ({kind})",
            )
        return DeviceCompatibility.COMPATIBLE, None
    return DeviceCompatibility.CPU_ONLY, None


def _category_for_builtin(spec: ModelSpec) -> str:
    if spec.backend_id == "demucs_infer":
        return "Multi-Stem" if len(spec.stems) >= 4 else f"Demucs ({len(spec.stems)}-stem)"
    return f"{spec.architecture} ({len(spec.stems)}-stem)"


def _weights_bytes(spec: ModelSpec) -> int:
    return sum(a.size_bytes for a in spec.artifacts if a.role == "weights" and a.size_bytes > 0)


def _metadata_for_spec(
    spec: ModelSpec,
    *,
    category: str | None = None,
    installed: bool = False,
    overlay: ModelOverlay | None = None,
) -> ModelMetadata:
    w_size = _weights_bytes(spec)
    resolved_cat = category if category is not None else (
        "Custom / Local" if spec.source == ModelSource.LOCAL else _category_for_builtin(spec)
    )
    ov = overlay if overlay is not None else ModelOverlay()
    return ModelMetadata(
        id=spec.id,
        name=ov.display_name or spec.name,
        category=resolved_cat,
        stems=list(spec.stems),
        checkpoint=spec.artifacts[0].filename if spec.artifacts else "",
        installed=installed,
        architecture=spec.architecture,
        backend_id=spec.backend_id,
        size_bytes=w_size,
        source=spec.source.value,
        author=ov.author,
        publish_date=ov.publish_date,
        notes=ov.notes,
        description=ov.description,
        recommended_tags=list(ov.recommended_tags),
        estimated_min_vram_gb=ov.estimated_min_vram_gb,
    )


@final
class ModelManager:
    def __init__(
        self,
        *,
        catalog_path: Path | None = None,
        pymss_catalog_path: Path | None = None,
        artifact_store: ArtifactStore | None = None,
        local_store: LocalModelStore | None = None,
        include_pymss_catalog: bool = True,
        recommended_path: Path | None = None,
        user_overlay_path: Path | None = None,
    ) -> None:
        self.python_exe: Path = get_python_exe()
        self.src_dir: Path = get_src_dir()
        self._lock: threading.RLock = threading.RLock()
        self._artifact_store: ArtifactStore = artifact_store if artifact_store is not None else ArtifactStore()
        self._local_store: LocalModelStore = local_store if local_store is not None else LocalModelStore()
        self._pymss_catalog_path: Path | None = pymss_catalog_path
        self._include_pymss_catalog: bool = include_pymss_catalog
        self._builtin_specs: dict[str, ModelSpec] = load_builtin_catalog(catalog_path)
        self.specs: dict[str, ModelSpec] = {}
        self.models: dict[str, ModelMetadata] = {}
        self._legacy_id_map: dict[str, str] = {}
        self.backend_states: dict[str, BackendState] = {}
        self.backend_details: dict[str, str | None] = {}
        self._recommended: dict[str, tuple[str, ...]] = load_recommended(recommended_path)
        overlay_file = (
            user_overlay_path
            if user_overlay_path is not None
            else self._artifact_store.managed_root.parent / "model_overlays.json"
        )
        self._user_overlay_store: UserOverlayStore = UserOverlayStore(overlay_file)
        self._user_overlays: dict[str, ModelOverlay] = self._user_overlay_store.load()
        self.overlays: dict[str, ModelOverlay] = {}
        self._measured_vram_provider: Callable[[str], float | None] | None = None
        self._load_all_catalog_sources()
        # Cold init checks .ready.json and file sizes only; full SHA-256 runs off the GUI thread.
        self.refresh_installed_status(verify_sha256=False)

    def _build_overlay(self, spec: ModelSpec, catalog_extra: ModelOverlay | None = None) -> ModelOverlay:
        base = ModelOverlay(
            recommended_tags=self._recommended.get(spec.id, ()),
            estimated_min_vram_gb=estimate_min_vram_gb(spec.architecture, _weights_bytes(spec)),
            vram_estimate_basis=VRAM_ESTIMATE_BASIS,
        )
        if catalog_extra is not None:
            base = base.merged(catalog_extra)
        user = self._user_overlays.get(spec.id)
        if user is not None:
            base = base.merged(user)
        self.overlays[spec.id] = base
        return base

    def _log_missing_recommended(self) -> None:
        missing = sorted(mid for mid in self._recommended if mid not in self.specs)
        if missing:
            logger.info("Recommended models absent from current catalog (skipped): %s", ", ".join(missing))

    def _load_all_catalog_sources(self) -> None:
        with self._lock:
            self.specs.clear()
            self.models.clear()
            self.overlays.clear()
            self._legacy_id_map.clear()

            # 1. Built-in authoritative specs
            for spec in self._builtin_specs.values():
                self.specs[spec.id] = spec
                self._legacy_id_map[spec.id] = spec.id
                for legacy_id in spec.legacy_ids:
                    self._legacy_id_map[legacy_id] = spec.id
                self.models[spec.id] = _metadata_for_spec(spec, overlay=self._build_overlay(spec))
                self._ensure_backend_registered(spec.backend_id)

            # 2. Packaged PyMSS catalog (SHA-256 verified models without torch/pymss imports)
            if self._include_pymss_catalog:
                try:
                    pymss_specs, pymss_cats, pymss_extras = load_pymss_catalog_full(self._pymss_catalog_path)
                    for spec in pymss_specs.values():
                        if spec.id in self.specs:
                            continue
                        if self._matches_builtin(spec):
                            continue
                        self.specs[spec.id] = spec
                        _ = self._legacy_id_map.setdefault(spec.id, spec.id)
                        for legacy_id in spec.legacy_ids:
                            _ = self._legacy_id_map.setdefault(legacy_id, spec.id)
                        self.models[spec.id] = _metadata_for_spec(
                            spec,
                            category=pymss_cats.get(spec.id),
                            overlay=self._build_overlay(spec, pymss_extras.get(spec.id)),
                        )
                        self._ensure_backend_registered(spec.backend_id)
                except Exception as exc:
                    logger.error("Failed loading PyMSS catalog: %s", exc)
                    self.backend_states["pymss_engine"] = BackendState.INCOMPATIBLE_RUNTIME
                    self.backend_details["pymss_engine"] = f"Catalog parse error: {exc}"

            # 3. Local user models
            for local_spec in self._local_store.load_specs().values():
                self.specs[local_spec.id] = local_spec
                _ = self._legacy_id_map.setdefault(local_spec.id, local_spec.id)
                self.models[local_spec.id] = _metadata_for_spec(
                    local_spec, category="Custom / Local", overlay=self._build_overlay(local_spec)
                )
                self._ensure_backend_registered(local_spec.backend_id)

            self._log_missing_recommended()

    def set_measured_vram_provider(self, provider: Callable[[str], float | None] | None) -> None:
        """Hooks benchmark-measured peak VRAM (per model id, for this GPU) into compatibility checks."""
        with self._lock:
            self._measured_vram_provider = provider

    def get_overlay(self, model_id: str) -> ModelOverlay:
        with self._lock:
            resolved = self._legacy_id_map.get(model_id, model_id)
            return self.overlays.get(resolved, ModelOverlay())

    def update_local_model_details(self, model_id: str, *, display_name: str, description: str) -> bool:
        """Edits a local model's display name/description without re-import (overlay only, spec_digest unchanged)."""
        with self._lock:
            resolved = self._legacy_id_map.get(model_id, model_id)
            spec = self.specs.get(resolved)
            if spec is None or spec.source != ModelSource.LOCAL:
                return False
            current = self._user_overlays.get(resolved, ModelOverlay())
            self._user_overlays[resolved] = current.with_user_edits(display_name=display_name, description=description)
            snapshot = dict(self._user_overlays)
        self._user_overlay_store.save(snapshot)
        with self._lock:
            meta = self.models.get(resolved)
            spec = self.specs.get(resolved)
            if meta is not None and spec is not None:
                ov = self._build_overlay(spec)
                meta.name = ov.display_name or spec.name
                meta.description = ov.description
        return True

    def _ensure_backend_registered(self, backend_id: str) -> None:
        _ = self.backend_states.setdefault(backend_id, BackendState.MISSING_DEPENDENCY)
        if self.backend_states[backend_id] != BackendState.AVAILABLE:
            _ = self.backend_details.setdefault(backend_id, _UNPROBED_DETAIL)

    def _matches_builtin(self, candidate: ModelSpec) -> bool:
        for b_spec in self._builtin_specs.values():
            if b_spec.backend_id == candidate.backend_id and (
                candidate.id == b_spec.id or candidate.id in b_spec.legacy_ids
            ):
                return True
        return False

    def apply_runtime_probe(
        self,
        available_backends: Iterable[str],
        unavailable_backends: Mapping[str, str] | None = None,
    ) -> None:
        """Updates backend availability from external runtime inspection (e.g., worker READY payload)."""
        avail_set = {str(b) for b in available_backends}
        unavail_map = {str(k): str(v) for k, v in (unavailable_backends or {}).items()}
        with self._lock:
            for bid in avail_set:
                self.backend_states[bid] = BackendState.AVAILABLE
                self.backend_details[bid] = None
            for bid, reason in unavail_map.items():
                lower = reason.lower()
                if "incompatible" in lower or "version" in lower:
                    self.backend_states[bid] = BackendState.INCOMPATIBLE_RUNTIME
                else:
                    self.backend_states[bid] = BackendState.MISSING_DEPENDENCY
                self.backend_details[bid] = reason
            known_bids = {s.backend_id for s in self.specs.values()}
            for bid in known_bids:
                if bid not in avail_set and bid not in unavail_map:
                    self.backend_states[bid] = BackendState.MISSING_DEPENDENCY
                    self.backend_details[bid] = (
                        f"Backend {bid!r} was not reported available by external worker runtime"
                    )

    def apply_ready_payload(self, ready: ReadyEventPayload) -> None:
        self.apply_runtime_probe(ready.available_backends, ready.unavailable_backends)

    def fetch_registry(self) -> bool:
        """Reloads catalog sources (no ML imports or network calls) and verifies installed weights."""
        self._load_all_catalog_sources()
        self.refresh_installed_status(verify_sha256=True)
        logger.info(
            "Loaded %d models (%d builtin)",
            len(self.models),
            len(self._builtin_specs),
        )
        return True

    def resolve_model_id(self, model_id: str) -> str:
        with self._lock:
            return self._legacy_id_map.get(model_id, model_id)

    def import_local_model(
        self,
        *,
        name: str,
        architecture: str,
        weights_path: Path,
        config_path: Path | None = None,
        storage_policy: LocalStoragePolicy = "copy",
        stems_override: tuple[str, ...] | None = None,
    ) -> ModelSpec:
        spec = self._local_store.import_model(
            name=name,
            architecture=architecture,
            weights_path=weights_path,
            config_path=config_path,
            storage_policy=storage_policy,
            stems_override=stems_override,
        )
        self._load_all_catalog_sources()
        self.refresh_installed_status(verify_sha256=False)
        return spec

    def remove_local_model(self, model_id: str) -> bool:
        resolved = self.resolve_model_id(model_id)
        removed = self._local_store.remove_model(resolved)
        if removed:
            with self._lock:
                dropped = self._user_overlays.pop(resolved, None) is not None
                snapshot = dict(self._user_overlays)
            if dropped:
                self._user_overlay_store.save(snapshot)
            self._load_all_catalog_sources()
            self.refresh_installed_status(verify_sha256=False)
        return removed

    def refresh_installed_status(self, *, verify_sha256: bool = True) -> None:
        """Refreshes installed status across builtin, PyMSS, and local models using ArtifactStore."""
        with self._lock:
            entries = [(mid, self.specs.get(mid)) for mid in self.models]

        computed: dict[str, tuple[bool, StorageLocation, int]] = {}
        for model_id, spec in entries:
            if spec is not None:
                detail = self._artifact_store.inspect_storage_detail(spec, verify_sha256=verify_sha256)
                computed[model_id] = (
                    detail.weights_state == WeightsState.PRESENT,
                    detail.location,
                    detail.managed_bytes,
                )
            else:
                computed[model_id] = (False, "none", 0)

        with self._lock:
            for model_id, (is_inst, loc, m_bytes) in computed.items():
                meta = self.models.get(model_id)
                if meta is not None:
                    meta.installed = is_inst
                    meta.storage_location = loc
                    meta.managed_bytes = m_bytes

    def download_model(
        self,
        model_id: str,
        *,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ResolvedArtifacts:
        """Downloads and SHA-256/size-verifies a catalog model into managed artifact_store."""
        spec = self.get_model_spec(model_id)
        if spec is None:
            raise ArtifactError("UNKNOWN_MODEL", f"Unknown model id: {model_id!r}", recoverable=False)
        if spec.source == ModelSource.LOCAL:
            raise ArtifactError("INVALID_DOWNLOAD_TARGET", "Local models cannot be downloaded from catalog", recoverable=False)
        self._artifact_store.ensure_disk_space(self._artifact_store.pending_download_bytes(spec))

        try:
            resolved = self._artifact_store.resolve(
                spec,
                offline_mode=False,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
        finally:
            detail = self._artifact_store.inspect_storage_detail(spec, verify_sha256=True)
            with self._lock:
                meta = self.models.get(spec.id)
                if meta is not None:
                    meta.installed = detail.weights_state == WeightsState.PRESENT
                    meta.storage_location = detail.location
                    meta.managed_bytes = detail.managed_bytes
        return resolved

    def delete_model_cache(self, model_id: str) -> int:
        """Deletes managed artifact_store files for a catalog model and refreshes its metadata."""
        spec = self.get_model_spec(model_id)
        if spec is None:
            return 0
        freed = self._artifact_store.delete_managed_artifacts(spec)
        detail = self._artifact_store.inspect_storage_detail(spec, verify_sha256=True)
        with self._lock:
            meta = self.models.get(spec.id)
            if meta is not None:
                meta.installed = detail.weights_state == WeightsState.PRESENT
                meta.storage_location = detail.location
                meta.managed_bytes = detail.managed_bytes
        return freed

    def required_download_bytes(self, model_ids: Iterable[str]) -> int:
        """Bytes still to download for the given models (finished files and resumable .part data excluded)."""
        total = 0
        for mid in dict.fromkeys(model_ids):
            spec = self.get_model_spec(mid)
            if spec is not None:
                total += self._artifact_store.pending_download_bytes(spec)
        return total

    def free_disk_bytes(self) -> int:
        return self._artifact_store.free_disk_bytes()

    def ensure_disk_space_for(self, model_ids: Iterable[str]) -> None:
        """Raises ArtifactError(INSUFFICIENT_DISK_SPACE) before a (queued) download starts."""
        self._artifact_store.ensure_disk_space(self.required_download_bytes(model_ids))

    def set_mirror_preference(self, preference: str) -> None:
        self._artifact_store.set_mirror_preference(preference)

    def verify_model_integrity(
        self,
        model_id: str,
        *,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> IntegrityReport:
        """On-demand full verification (runs on a worker thread); refreshes the model's installed flag."""
        spec = self.get_model_spec(model_id)
        if spec is None:
            raise ArtifactError("UNKNOWN_MODEL", f"Unknown model id: {model_id!r}", recoverable=False)
        report = self._artifact_store.verify_integrity(spec, progress_cb=progress_cb, cancel_event=cancel_event)
        with self._lock:
            meta = self.models.get(spec.id)
            if meta is not None:
                meta.installed = report.status in (IntegrityStatus.OK, IntegrityStatus.UNVERIFIABLE)
                if report.status == IntegrityStatus.MISSING:
                    meta.storage_location = "none"
        return report

    def get_partial_download_bytes(self) -> int:
        return self._artifact_store.partial_download_bytes()

    def cleanup_partial_downloads(self) -> int:
        """Removes every unlocked .partial download dir (also recent ones); returns how many were removed."""
        removed = self._artifact_store.cleanup_orphan_partials(min_age_sec=0.0)
        self.refresh_installed_status(verify_sha256=False)
        return removed

    def find_orphan_caches(self) -> list[OrphanCacheEntry]:
        with self._lock:
            specs = list(self.specs.values())
        return self._artifact_store.find_orphan_caches(specs)

    def delete_orphan_caches(self, entries: Iterable[OrphanCacheEntry]) -> int:
        return self._artifact_store.delete_orphan_caches(entries)

    def config_match_candidates(self, architecture: str, weights_bytes: int, *, limit: int = 6) -> list[ModelSpec]:
        """PyMSS catalog models of the same architecture, closest weights size first (size tracks dim/depth)."""
        with self._lock:
            pool = [
                s
                for s in self.specs.values()
                if s.backend_id == "pymss_engine"
                and s.source != ModelSource.LOCAL
                and s.architecture == architecture
                and any(a.role == "config" and a.urls for a in s.artifacts)
            ]
        pool.sort(key=lambda s: (abs(_weights_bytes(s) - weights_bytes), s.id))
        return pool[:limit]

    def match_pymss_config(
        self,
        architecture: str,
        weights_path: Path,
        *,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        limit: int = 6,
    ) -> ConfigMatch | None:
        """Downloads candidate catalog configs and returns the first one the checkpoint strictly loads into.

        Every candidate is validated in the isolated subprocess (load_state_dict with matching keys/shapes);
        a config is never suggested on size similarity alone.
        """
        weights_file = Path(weights_path).resolve()
        size = weights_file.stat().st_size
        candidates = self.config_match_candidates(architecture, size, limit=limit)
        out_dir = self._artifact_store.managed_root.parent / "matched_configs"
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, cand in enumerate(candidates):
            if cancel_event is not None and cancel_event.is_set():
                raise ArtifactError("MATCH_CANCELLED", "Config matching cancelled by user", recoverable=True)
            if progress_cb is not None:
                progress_cb(idx, len(candidates), cand.name)
            cfg_art = next(a for a in cand.artifacts if a.role == "config")
            dest = out_dir / f"{cand.id}.yaml"
            try:
                if not dest.is_file() or dest.stat().st_size == 0:
                    _ = self._artifact_store.fetch_small_file(cfg_art.urls, dest, cancel_event=cancel_event)
                _ = self._local_store.validate_candidate(architecture, weights_file, dest)
            except ArtifactError as exc:
                if exc.code in ("DOWNLOAD_CANCELLED", "MATCH_CANCELLED"):
                    raise
                logger.info("Config candidate %s unavailable: %s", cand.id, exc.message)
                continue
            except Exception as exc:
                logger.info("Config candidate %s rejected: %s", cand.id, exc)
                continue
            return ConfigMatch(config_path=dest, source_model_id=cand.id, source_model_name=cand.name)
        return None

    def get_managed_cache_bytes(self) -> int:
        return self._artifact_store.managed_cache_bytes()

    def get_managed_cache_dir(self) -> Path:
        return self._artifact_store.managed_root

    def get_model_hub_info(
        self,
        model_id: str,
        *,
        cuda_available: bool = False,
        vram_gb: float = 0.0,
        vram_limit_gb: float = 0.0,
        verify_sha256: bool = False,
    ) -> ModelHubInfo | None:
        with self._lock:
            resolved = self._legacy_id_map.get(model_id, model_id)
            spec = self.specs.get(resolved)
            meta = self.models.get(resolved)
            overlay = self.overlays.get(resolved, ModelOverlay())
            provider = self._measured_vram_provider
        if spec is None or meta is None:
            return None
        measured: float | None = None
        if provider is not None:
            try:
                measured = provider(resolved)
            except Exception as exc:
                logger.warning("Measured VRAM provider failed for %s: %s", resolved, exc)

        detail = self._artifact_store.inspect_storage_detail(spec, verify_sha256=verify_sha256)
        weights_state = detail.weights_state
        storage_loc = detail.location
        if not verify_sha256 and storage_loc == "none" and meta.installed and meta.storage_location == "legacy":
            weights_state = WeightsState.PRESENT
            storage_loc = "legacy"
        backend_state, backend_detail = self.get_backend_state(spec.backend_id)
        dev_compat, dev_detail = compute_device_compatibility(
            spec,
            cuda_available=cuda_available,
            vram_gb=vram_gb,
            vram_limit_gb=vram_limit_gb,
            estimated_min_vram_gb=overlay.estimated_min_vram_gb,
            measured_min_vram_gb=measured,
        )
        vram_req = resolve_vram_requirement(
            spec,
            vram_gb=vram_gb,
            vram_limit_gb=vram_limit_gb,
            estimated_min_vram_gb=overlay.estimated_min_vram_gb,
            measured_min_vram_gb=measured,
        )
        return ModelHubInfo(
            spec=spec,
            metadata=meta,
            weights_state=weights_state,
            storage_location=storage_loc,
            managed_bytes=detail.managed_bytes,
            legacy_path=detail.legacy_path,
            backend_state=backend_state,
            backend_detail=backend_detail,
            device_compatibility=dev_compat,
            device_detail=dev_detail,
            overlay=overlay,
            vram=vram_req,
        )

    def get_all_models(self) -> list[ModelMetadata]:
        with self._lock:
            return list(self.models.values())

    def get_model(self, model_id: str) -> ModelMetadata | None:
        with self._lock:
            resolved = self._legacy_id_map.get(model_id, model_id)
            return self.models.get(resolved)

    def get_model_spec(self, model_id: str) -> ModelSpec | None:
        with self._lock:
            resolved = self._legacy_id_map.get(model_id, model_id)
            return self.specs.get(resolved)

    def get_backend_state(self, backend_id: str) -> tuple[BackendState, str | None]:
        with self._lock:
            return (
                self.backend_states.get(backend_id, BackendState.MISSING_DEPENDENCY),
                self.backend_details.get(backend_id, _UNPROBED_DETAIL if backend_id not in self.backend_states else None),
            )

