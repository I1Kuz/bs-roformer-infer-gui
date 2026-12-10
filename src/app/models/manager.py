import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import final

from app.core.logging import get_logger
from app.core.paths import get_python_exe, get_src_dir
from app.inference.adapters.base import ProgressCallback, ResolvedArtifacts
from app.inference.artifacts import ArtifactError, ArtifactStore, StorageLocation
from app.inference.contracts import ReadyEventPayload
from app.models.catalog import load_builtin_catalog
from app.models.catalog.pymss_catalog import load_pymss_catalog
from app.models.contracts import BackendState, DeviceCompatibility, ModelSource, ModelSpec, WeightsState
from app.models.local_store import LocalModelStore, LocalStoragePolicy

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


def compute_device_compatibility(
    spec: ModelSpec,
    *,
    cuda_available: bool,
    vram_gb: float,
) -> tuple[DeviceCompatibility, str | None]:
    ds = spec.device_support
    if not ds.supports_cuda and not ds.supports_cpu:
        return DeviceCompatibility.INCOMPATIBLE, "No supported compute device declared"
    if not cuda_available:
        if ds.supports_cpu:
            return DeviceCompatibility.CPU_ONLY, None
        return DeviceCompatibility.INCOMPATIBLE, "CUDA GPU required"
    if ds.supports_cuda:
        min_vram = ds.measured_min_vram_gb
        if min_vram is not None and vram_gb > 0.0 and vram_gb < min_vram:
            return DeviceCompatibility.INSUFFICIENT_VRAM_WARNING, f"{vram_gb:.1f} / {min_vram:.1f} GB VRAM"
        return DeviceCompatibility.COMPATIBLE, None
    return DeviceCompatibility.CPU_ONLY, None


def _category_for_builtin(spec: ModelSpec) -> str:
    if spec.backend_id == "demucs_infer":
        return "Multi-Stem" if len(spec.stems) >= 4 else f"Demucs ({len(spec.stems)}-stem)"
    return f"{spec.architecture} ({len(spec.stems)}-stem)"


def _metadata_for_spec(
    spec: ModelSpec,
    *,
    category: str | None = None,
    installed: bool = False,
) -> ModelMetadata:
    w_size = sum(a.size_bytes for a in spec.artifacts if a.role == "weights" and a.size_bytes > 0)
    resolved_cat = category if category is not None else (
        "Custom / Local" if spec.source == ModelSource.LOCAL else _category_for_builtin(spec)
    )
    return ModelMetadata(
        id=spec.id,
        name=spec.name,
        category=resolved_cat,
        stems=list(spec.stems),
        checkpoint=spec.artifacts[0].filename if spec.artifacts else "",
        installed=installed,
        architecture=spec.architecture,
        backend_id=spec.backend_id,
        size_bytes=w_size,
        source=spec.source.value,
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
        self._load_all_catalog_sources()
        # Cold init checks .ready.json and file sizes only; full SHA-256 runs off the GUI thread.
        self.refresh_installed_status(verify_sha256=False)

    def _load_all_catalog_sources(self) -> None:
        with self._lock:
            self.specs.clear()
            self.models.clear()
            self._legacy_id_map.clear()

            # 1. Built-in authoritative specs
            for spec in self._builtin_specs.values():
                self.specs[spec.id] = spec
                self._legacy_id_map[spec.id] = spec.id
                for legacy_id in spec.legacy_ids:
                    self._legacy_id_map[legacy_id] = spec.id
                self.models[spec.id] = _metadata_for_builtin_or_spec(spec)
                self._ensure_backend_registered(spec.backend_id)

            # 2. Packaged PyMSS catalog (SHA-256 verified models without torch/pymss imports)
            if self._include_pymss_catalog:
                try:
                    pymss_specs, pymss_cats = load_pymss_catalog(self._pymss_catalog_path)
                    for spec in pymss_specs.values():
                        if spec.id in self.specs:
                            continue
                        if self._matches_builtin(spec):
                            continue
                        self.specs[spec.id] = spec
                        _ = self._legacy_id_map.setdefault(spec.id, spec.id)
                        for legacy_id in spec.legacy_ids:
                            _ = self._legacy_id_map.setdefault(legacy_id, spec.id)
                        self.models[spec.id] = _metadata_for_spec(spec, category=pymss_cats.get(spec.id))
                        self._ensure_backend_registered(spec.backend_id)
                except Exception as exc:
                    logger.error("Failed loading PyMSS catalog: %s", exc)
                    self.backend_states["pymss_engine"] = BackendState.INCOMPATIBLE_RUNTIME
                    self.backend_details["pymss_engine"] = f"Catalog parse error: {exc}"

            # 3. Local user models
            for local_spec in self._local_store.load_specs().values():
                self.specs[local_spec.id] = local_spec
                _ = self._legacy_id_map.setdefault(local_spec.id, local_spec.id)
                self.models[local_spec.id] = _metadata_for_spec(local_spec, category="Custom / Local")
                self._ensure_backend_registered(local_spec.backend_id)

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
        verify_sha256: bool = False,
    ) -> ModelHubInfo | None:
        with self._lock:
            resolved = self._legacy_id_map.get(model_id, model_id)
            spec = self.specs.get(resolved)
            meta = self.models.get(resolved)
        if spec is None or meta is None:
            return None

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


def _metadata_for_builtin_or_spec(spec: ModelSpec) -> ModelMetadata:
    return _metadata_for_spec(spec)
