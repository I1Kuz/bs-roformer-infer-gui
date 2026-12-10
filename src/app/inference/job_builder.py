from __future__ import annotations

import contextlib
import hashlib
import json
import re
import shutil
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, final

from app.core.logging import get_logger
from app.core.validation import ContractValidationError
from app.inference.contracts import (
    ArtifactPolicy,
    AudioExportFormat,
    ClippingPolicy,
    ConflictPolicy,
    DevicePolicy,
    ExportPolicy,
    InferenceDevice,
    InputFingerprint,
    JobRequestSnapshot,
    JobResult,
    PublishManifest,
    SampleRateMode,
)
from app.inference.file_lock import nonblocking_lock
from app.models.contracts import (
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

if TYPE_CHECKING:
    from app.models.manager import ModelMetadata

logger = get_logger(__name__)

_HASH_CHUNK_BYTES = 1024 * 1024


def compute_input_fingerprint(input_file: str | Path) -> InputFingerprint:
    """Streams an audio file once to compute exact byte size and SHA-256 fingerprint."""
    path = Path(input_file)
    if not path.is_file():
        raise ContractValidationError("INPUT_FILE_MISSING", f"Input file not found: {path}")

    hasher = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            hasher.update(chunk)

    if total_bytes <= 0:
        raise ContractValidationError("UNSUPPORTED_INPUT", f"Input file is empty: {path}")

    return InputFingerprint(size_bytes=total_bytes, sha256=hasher.hexdigest())


def normalize_bs_roformer_chunk_preset(raw_preset: str) -> str:
    """Maps legacy GUI chunk preset labels/keys to lowercase v1 schema keys."""
    token = raw_preset.strip().lower()
    for candidate in ("auto", "small", "medium", "big", "huge"):
        if token == candidate or token.startswith(f"{candidate} "):
            return candidate
    return "auto"


# Options edited through the shared main-window controls (chunk/overlap slider, batch, TTA).
COMMON_CONTROL_KEYS: frozenset[str] = frozenset({"chunk_preset", "roformer_overlap", "batch_size", "tta"})


def apply_option_overrides(
    spec: ModelSpec,
    base: Mapping[str, object],
    overrides: Mapping[str, object] | None,
) -> dict[str, object]:
    """Applies saved per-architecture overrides; keys unknown to the schema or invalid values are dropped."""
    out = dict(base)
    for key, val in (overrides or {}).items():
        field_spec = spec.parameter_schema.get(key)
        if field_spec is None:
            logger.debug("Ignoring override %r unknown to %s", key, spec.id)
            continue
        try:
            out[key] = field_spec.validate_value(val, key)
        except ContractValidationError as exc:
            logger.warning("Ignoring invalid saved override %s=%r for %s: %s", key, val, spec.id, exc)
    return out


def parse_option_text(field_spec: ParameterFieldSpec, text: str) -> int | float | bool | str | None:
    """Parses a UI text value for a schema field ('Auto'/'' → None for nullable fields) and validates it."""
    token = text.strip()
    if field_spec.nullable and token.lower() in ("", "auto", "native", "none"):
        return None
    value: object
    if field_spec.type == "int":
        try:
            value = int(token)
        except ValueError as exc:
            raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{token!r} is not an integer") from exc
    elif field_spec.type == "float":
        try:
            value = float(token.replace(",", "."))
        except ValueError as exc:
            raise ContractValidationError("INVALID_PARAMETER_VALUE", f"{token!r} is not a number") from exc
    elif field_spec.type == "bool":
        value = token.lower() in ("1", "true", "yes", "on")
    else:
        value = token
    return field_spec.validate_value(value, "value")


def matching_preset_id(spec: ModelSpec, options: Mapping[str, object]) -> str | None:
    """Returns the preset whose every option equals the effective options (UI shows 'Custom' otherwise)."""
    for preset in spec.presets:
        if all(options.get(k) == v for k, v in preset.options.items()):
            return preset.id
    return None


def build_raw_options_for_spec(
    spec: ModelSpec,
    *,
    chunk_size_preset: str = "Auto",
    overlap: int = 4,
    tta: bool = False,
    batch_size: int = 1,
    overrides: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Resolves schema-valid raw options for a ModelSpec from GUI/session controls + saved arch overrides."""
    schema = spec.parameter_schema
    if spec.backend_id == "pymss_engine" and "chunk_preset" in schema:
        opts: dict[str, object] = {
            "chunk_preset": normalize_bs_roformer_chunk_preset(chunk_size_preset),
            "roformer_overlap": max(1, min(16, int(overlap))),
        }
        if "batch_size" in schema:
            opts["batch_size"] = max(1, min(16, int(batch_size)))
        if "tta" in schema:
            opts["tta"] = bool(tta)
        extra = {k: v for k, v in (overrides or {}).items() if k not in COMMON_CONTROL_KEYS}
        return apply_option_overrides(spec, opts, extra)

    # Prefer balanced preset when available, otherwise fall back to first preset or schema defaults.
    base: dict[str, object]
    if spec.presets:
        chosen = next((p for p in spec.presets if p.id == "balanced"), spec.presets[0])
        base = dict(chosen.options)
    else:
        base = {k: field.default for k, field in schema.items()}

    extra = {k: v for k, v in (overrides or {}).items() if k not in COMMON_CONTROL_KEYS}
    base = apply_option_overrides(spec, base, extra)
    if "batch_size" in schema:
        base["batch_size"] = max(1, min(16, int(batch_size)))
    if "tta" in schema:
        base["tta"] = bool(tta)
    return base


def build_legacy_bs_roformer_spec(
    model_id: str,
    metadata: ModelMetadata | None = None,
) -> ModelSpec:
    """Builds a validated ModelSpec for a fallback dynamic RoFormer ID without importing ML libraries."""
    raw_id = model_id.strip() or "default"
    slug = re.sub(r"[^a-z0-9._-]", "-", raw_id.lower()).strip("._-") or "default"
    while ".." in slug:
        slug = slug.replace("..", "-")
    if not slug.startswith("dynamic."):
        slug = f"dynamic.pymss_engine.{slug}"
    normalized_id = slug[:128].strip("._-")

    raw_stems = [s.strip() for s in (metadata.stems if metadata else []) if s.strip()]
    clean_stems: list[str] = []
    seen_ci: set[str] = set()
    for stem in raw_stems:
        tok = re.sub(r"[^a-zA-Z0-9_-]", "_", stem)[:64] or "stem"
        if tok.casefold() not in seen_ci:
            seen_ci.add(tok.casefold())
            clean_stems.append(tok)
    if not clean_stems:
        clean_stems = ["vocals"]

    derived: tuple[DerivedOutputSpec, ...] = ()
    if "instrumental" not in {s.casefold() for s in clean_stems}:
        derived = (
            DerivedOutputSpec(
                name="instrumental",
                operation="mixture_minus",
                sources=(clean_stems[0],),
                default_enabled=True,
            ),
        )

    checkpoint = metadata.checkpoint.strip() if metadata and metadata.checkpoint.strip() else "model.ckpt"
    checkpoint = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", checkpoint)
    while ".." in checkpoint:
        checkpoint = checkpoint.replace("..", "_")
    if not checkpoint:
        checkpoint = "model.ckpt"

    rev_hash = sha256_canonical_json({"id": raw_id, "checkpoint": checkpoint, "stems": clean_stems})[:12]

    return ModelSpec(
        schema_version=SCHEMA_VERSION,
        id=normalized_id,
        revision=f"dynamic-{rev_hash}",
        name=(metadata.name.strip() if metadata and metadata.name.strip() else raw_id),
        architecture="bs_roformer",
        backend_id="pymss_engine",
        source=ModelSource.BACKEND_DYNAMIC,
        integrity_level=IntegrityLevel.SIZE_ONLY,
        stems=tuple(clean_stems),
        derived_outputs=derived,
        audio_contract=AudioContractSpec(
            native_sample_rate=44100,
            canonical_channels=2,
            supported_channels=("mono", "stereo"),
            stereo_to_mono_policy="average",
            length_tolerance_samples=512,
        ),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True, measured_min_vram_gb=None),
        parameter_schema=MappingProxyType(
            {
                "chunk_preset": ParameterFieldSpec(
                    type="enum",
                    unit="preset",
                    default="auto",
                    enum=("auto", "small", "medium", "big", "huge"),
                    requires_reload=False,
                ),
                "roformer_overlap": ParameterFieldSpec(
                    type="int",
                    unit="steps",
                    default=4,
                    min=1,
                    max=16,
                    requires_reload=False,
                ),
            }
        ),
        presets=(
            ModelPresetSpec(
                id="balanced",
                label="Balanced",
                options=MappingProxyType({"chunk_preset": "auto", "roformer_overlap": 4}),
            ),
        ),
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename=checkpoint,
                size_bytes=0,
                sha256=None,
                provider="pymss_engine",
                urls=(),
                required=True,
            ),
        ),
        legacy_ids=(raw_id,),
    )


def recover_published_job_result(snapshot: JobRequestSnapshot) -> JobResult | None:
    """Checks target_dir/manifest.json and reconstructs JobResult if fully committed and valid."""
    target_dir = Path(snapshot.output_policy.target_dir)
    manifest_path = target_dir / "manifest.json"
    if not manifest_path.is_file():
        return None

    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
        raw_obj: object = json.loads(raw_text)
        manifest = PublishManifest.from_dict(raw_obj)
    except Exception as exc:
        logger.warning("Invalid publish manifest at %s: %s", manifest_path, exc)
        return None

    if (
        manifest.job_id != snapshot.job_id
        or manifest.spec_digest != snapshot.spec_digest
        or manifest.request_digest != snapshot.request_digest
        or manifest.model_id != snapshot.model_spec_snapshot.id
    ):
        logger.warning(
            "Manifest identity mismatch at %s (manifest job_id=%s expected=%s)",
            manifest_path,
            manifest.job_id,
            snapshot.job_id,
        )
        return None

    resolved_target = target_dir.resolve()
    for file_info in manifest.created_files:
        file_path = Path(file_info.path)
        try:
            resolved_file = file_path.resolve()
            if not resolved_file.is_relative_to(resolved_target):
                logger.warning("Manifest file outside target_dir: %s", file_path)
                return None
            if not resolved_file.is_file():
                logger.warning("Manifest file missing on disk: %s", file_path)
                return None
            stat_size = resolved_file.stat().st_size
            if stat_size <= 0 or stat_size != file_info.size_bytes:
                logger.warning(
                    "Manifest file size mismatch for %s (disk=%d manifest=%d)",
                    file_path,
                    stat_size,
                    file_info.size_bytes,
                )
                return None
        except OSError as exc:
            logger.warning("Failed to verify manifest file %s: %s", file_path, exc)
            return None

    return JobResult(
        job_id=snapshot.job_id,
        status="Finished",
        output_dir=str(target_dir),
        manifest_path=str(manifest_path),
        resolved_device=manifest.resolved_device,
        resolved_options=manifest.resolved_options,
        source_sample_rate=manifest.source_sample_rate,
        processing_sample_rate=manifest.processing_sample_rate,
        export_sample_rate=manifest.export_sample_rate,
        attenuation_factor=manifest.attenuation_factor,
        skipped_existing=False,
        reused_from_job_id=None,
        created_files=manifest.created_files,
        existing_files=(),
        warnings=manifest.warnings,
    )


def cleanup_orphan_staging(base_dir: Path, *, job_id: str | None = None) -> int:
    """Removes abandoned .staging-<job_id> directories only when their OS lock is unheld."""
    if not base_dir.is_dir():
        return 0

    cleaned = 0
    if job_id is not None:
        candidates = [base_dir / f".staging-{job_id}"]
    else:
        candidates = [p for p in base_dir.iterdir() if p.is_dir() and p.name.startswith(".staging-")]

    for staging_dir in candidates:
        if not staging_dir.is_dir():
            continue
        lock_path = base_dir / f"{staging_dir.name}.lock"
        acquired = False
        with nonblocking_lock(lock_path) as locked:
            if not locked:
                logger.debug("Skipping locked staging directory: %s", staging_dir)
                continue
            acquired = True
            shutil.rmtree(staging_dir, ignore_errors=True)
            if not staging_dir.exists():
                cleaned += 1
        if acquired:
            with contextlib.suppress(OSError):
                lock_path.unlink(missing_ok=True)
    return cleaned


@final
class JobPreparationService:
    """Builds immutable JobRequestSnapshot instances off the GUI thread."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=max(1, max_workers),
            thread_name_prefix="job-prep",
        )

    def prepare_snapshot(
        self,
        *,
        input_file: str | Path,
        model_spec: ModelSpec,
        raw_options: Mapping[str, object] | None = None,
        derived_outputs_enabled: tuple[str, ...] | None = None,
        device_policy: DevicePolicy | None = None,
        artifact_policy: ArtifactPolicy | None = None,
        export_policy: ExportPolicy | None = None,
        base_output_dir: str | Path,
        job_id: str | None = None,
        created_at: str | None = None,
        export_stems: tuple[str, ...] | None = None,
    ) -> JobRequestSnapshot:
        """Validates spec/options, hashes input_file, and freezes a JobRequestSnapshot."""
        resolved_job_id = job_id or str(uuid.uuid4())
        resolved_created_at = created_at or datetime.now(UTC).isoformat().replace("+00:00", "Z")
        fingerprint = compute_input_fingerprint(input_file)

        if derived_outputs_enabled is None:
            derived = tuple(d.name for d in model_spec.derived_outputs if d.default_enabled)
        else:
            derived = tuple(derived_outputs_enabled)

        return JobRequestSnapshot.create(
            job_id=resolved_job_id,
            created_at=resolved_created_at,
            input_file=str(Path(input_file)),
            input_fingerprint=fingerprint,
            model_spec=model_spec,
            raw_options=raw_options,
            derived_outputs_enabled=derived,
            device_policy=device_policy or DevicePolicy(requested_device=InferenceDevice.AUTO),
            artifact_policy=artifact_policy or ArtifactPolicy(offline_mode=False),
            export_policy=export_policy
            or ExportPolicy(
                format=AudioExportFormat.WAV_32_FLOAT,
                sample_rate_mode=SampleRateMode.MODEL_NATIVE,
                conflict_policy=ConflictPolicy.NEW_RUN_DIR,
                clipping_policy=ClippingPolicy.WARN_ONLY,
            ),
            base_output_dir=str(Path(base_output_dir)),
            export_stems=tuple(export_stems) if export_stems is not None else None,
        )

    def prepare_snapshot_async(
        self,
        *,
        input_file: str | Path,
        model_spec: ModelSpec,
        raw_options: Mapping[str, object] | None = None,
        derived_outputs_enabled: tuple[str, ...] | None = None,
        device_policy: DevicePolicy | None = None,
        artifact_policy: ArtifactPolicy | None = None,
        export_policy: ExportPolicy | None = None,
        base_output_dir: str | Path,
        job_id: str | None = None,
        on_done: Callable[[JobRequestSnapshot | None, Exception | None], None] | None = None,
        export_stems: tuple[str, ...] | None = None,
    ) -> Future[JobRequestSnapshot]:
        """Schedules snapshot preparation in a background thread without blocking the Tk UI."""
        # Copy mutable raw_options eagerly on caller thread so UI changes cannot race.
        frozen_opts = dict(raw_options) if raw_options is not None else None

        def _run() -> JobRequestSnapshot:
            return self.prepare_snapshot(
                input_file=input_file,
                model_spec=model_spec,
                raw_options=frozen_opts,
                derived_outputs_enabled=derived_outputs_enabled,
                device_policy=device_policy,
                artifact_policy=artifact_policy,
                export_policy=export_policy,
                base_output_dir=base_output_dir,
                job_id=job_id,
                export_stems=export_stems,
            )

        future = self._executor.submit(_run)
        if on_done is not None:
            def _notify(fut: Future[JobRequestSnapshot]) -> None:
                try:
                    snap = fut.result()
                except Exception as exc:
                    on_done(None, exc)
                else:
                    on_done(snap, None)

            future.add_done_callback(_notify)
        return future

    def shutdown(self, *, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
