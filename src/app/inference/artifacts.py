from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import urllib.parse
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast, final

from app.core.logging import get_logger
from app.core.paths import get_models_dir
from app.inference.adapters.base import ProgressCallback, ResolvedArtifacts
from app.inference.file_lock import ExclusiveFileLock, nonblocking_lock
from app.models.contracts import (
    ArtifactSpec,
    IntegrityLevel,
    ModelSource,
    ModelSpec,
    WeightsState,
    validate_model_id,
    validate_safe_path_token,
)

logger = get_logger(__name__)

_HASH_CHUNK_BYTES = 1024 * 1024

DownloaderFn = Callable[[Sequence[str], Path, ProgressCallback | None], None]


class ArtifactError(RuntimeError):
    """Structured error raised by ArtifactStore."""

    def __init__(self, code: str, message: str, *, recoverable: bool = True) -> None:
        super().__init__(message)
        self.code: str = code
        self.message: str = message
        self.recoverable: bool = recoverable


def compute_file_digest(path: Path) -> tuple[int, str]:
    """Streams a file once to compute exact byte size and SHA-256 hex digest."""
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            hasher.update(chunk)
    return total, hasher.hexdigest()


def verify_artifact_file(
    path: Path,
    artifact: ArtifactSpec,
    *,
    require_sha256: bool,
    check_hash: bool = True,
) -> bool:
    """Checks existence, byte size, and optionally SHA-256."""
    if not path.is_file():
        return False
    try:
        stat_size = path.stat().st_size
    except OSError:
        return False
    if stat_size <= 0:
        return False
    if artifact.size_bytes > 0 and stat_size != artifact.size_bytes:
        return False
    if not check_hash:
        return True
    if artifact.sha256 is not None:
        actual_size, actual_sha = compute_file_digest(path)
        if artifact.size_bytes > 0 and actual_size != artifact.size_bytes:
            return False
        if actual_sha != artifact.sha256:
            return False
    elif require_sha256:
        return False
    return True


def _default_http_downloader(
    urls: Sequence[str],
    dest_part: Path,
    progress_cb: ProgressCallback | None = None,
) -> None:
    import requests

    if not urls:
        raise ArtifactError("ARTIFACT_DOWNLOAD_FAILED", "No download URLs provided", recoverable=True)

    last_err: Exception | None = None
    dest_part.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            last_err = ArtifactError("INVALID_DOWNLOAD_URL", f"Unsupported URL scheme: {parsed.scheme!r}", recoverable=False)
            continue
        try:
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                with dest_part.open("wb") as out_f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        _ = out_f.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb is not None and total > 0:
                            pct = max(0.0, min(1.0, downloaded / total))
                            progress_cb("downloading", pct, f"{int(pct * 100)}%")
                    out_f.flush()
                    os.fsync(out_f.fileno())
            return
        except Exception as exc:
            last_err = exc
            with contextlib.suppress(OSError):
                dest_part.unlink(missing_ok=True)

    raise ArtifactError(
        "ARTIFACT_DOWNLOAD_FAILED",
        f"Failed to download artifact {dest_part.name}: {last_err}",
        recoverable=True,
    ) from last_err


def _resolve_local_source_path(url_or_path: str) -> Path:
    parsed = urllib.parse.urlparse(url_or_path)
    if parsed.scheme == "file":
        unquoted = urllib.parse.unquote(parsed.path)
        if parsed.netloc and parsed.netloc not in ("localhost", "127.0.0.1"):
            return Path(f"//{parsed.netloc}{unquoted}")
        if os.name == "nt":
            unquoted = re.sub(r"^/([A-Za-z]:)", r"\1", unquoted)
        return Path(unquoted)
    return Path(url_or_path)


@final
class ArtifactStore:
    """Manages verified local model artifacts with OS locks, atomic readiness markers, and offline guarantees."""

    def __init__(
        self,
        managed_root: Path | None = None,
        *,
        legacy_cache_dirs: Sequence[Path] | None = None,
        downloader: DownloaderFn | None = None,
    ) -> None:
        self.managed_root: Path = (managed_root if managed_root is not None else get_models_dir() / "artifact_store").resolve()
        self.managed_root.mkdir(parents=True, exist_ok=True)
        self.legacy_cache_dirs: tuple[Path, ...] = (
            tuple(legacy_cache_dirs)
            if legacy_cache_dirs is not None
            else (
                self.managed_root.parent,
                Path.home() / ".cache" / "pymss" / "models",
                Path.home() / ".cache" / "bs-roformer-infer",
            )
        )
        self._downloader: DownloaderFn = downloader if downloader is not None else _default_http_downloader
        _ = self.cleanup_orphan_partials()

    def cleanup_orphan_partials(self) -> int:
        """Removes abandoned .partial directories whose sibling .partial.lock is not held by a live process."""
        if not self.managed_root.is_dir():
            return 0
        cleaned = 0
        for partial_dir in list(self.managed_root.rglob(".partial")):
            if not partial_dir.is_dir():
                continue
            lock_path = partial_dir.parent / ".partial.lock"
            acquired = False
            with nonblocking_lock(lock_path) as locked:
                if not locked:
                    continue
                acquired = True
                shutil.rmtree(partial_dir, ignore_errors=True)
                if not partial_dir.exists():
                    cleaned += 1
            if acquired:
                with contextlib.suppress(OSError):
                    lock_path.unlink(missing_ok=True)
        return cleaned

    def _safe_model_rev_dir(self, spec: ModelSpec) -> Path:
        _ = validate_safe_path_token(spec.backend_id, "backend_id")
        _ = validate_model_id(spec.id)
        _ = validate_safe_path_token(spec.revision, "revision")
        target = (self.managed_root / spec.backend_id / spec.id / spec.revision).resolve()
        if not target.is_relative_to(self.managed_root):
            raise ArtifactError("UNSAFE_PATH_TOKEN", f"Artifact directory escapes managed_root: {target}", recoverable=False)
        return target

    def _safe_artifact_path(self, base_dir: Path, filename: str) -> Path:
        _ = validate_safe_path_token(filename, "artifact.filename")
        target = (base_dir / filename).resolve()
        if not target.is_relative_to(self.managed_root):
            raise ArtifactError("UNSAFE_PATH_TOKEN", f"Artifact path escapes managed_root: {target}", recoverable=False)
        return target

    def _build_resolved(self, spec: ModelSpec, resolved_paths: dict[str, Path]) -> ResolvedArtifacts:
        files_by_role: dict[str, list[Path]] = {}
        primary_weights: Path | None = None
        config_file: Path | None = None
        for art in spec.artifacts:
            path = resolved_paths.get(art.filename)
            if path is None:
                continue
            files_by_role.setdefault(art.role, []).append(path)
            if art.role == "weights" and primary_weights is None:
                primary_weights = path
            elif art.role == "config" and config_file is None:
                config_file = path
        if primary_weights is None:
            raise ArtifactError("MISSING_WEIGHTS_ARTIFACT", f"No weights resolved for {spec.id}", recoverable=False)
        return ResolvedArtifacts(
            files_by_role={role: tuple(paths) for role, paths in files_by_role.items()},
            primary_weights=primary_weights,
            config_file=config_file,
        )

    def _find_verified_legacy_artifacts(self, spec: ModelSpec) -> dict[str, Path] | None:
        has_verified_weights = any(a.role == "weights" and a.sha256 is not None for a in spec.artifacts)
        if spec.integrity_level != IntegrityLevel.SHA256 and not has_verified_weights:
            return None
        candidate_slugs = [spec.id, *spec.legacy_ids]
        for cache_root in self.legacy_cache_dirs:
            if not cache_root.is_dir():
                continue
            for slug in candidate_slugs:
                candidate_dir = cache_root / slug
                if not candidate_dir.is_dir():
                    continue
                found: dict[str, Path] = {}
                matched_weight_paths: list[Path] = []
                ok = True
                # Resolve required weights first (supports renamed legacy files whose SHA-256 matches 1:1)
                for art in spec.artifacts:
                    if not art.required or art.role == "config":
                        continue
                    req_sha = spec.integrity_level == IntegrityLevel.SHA256 or art.role == "weights"
                    candidate_file = candidate_dir / art.filename
                    if verify_artifact_file(candidate_file, art, require_sha256=req_sha):
                        resolved_item = candidate_file.resolve()
                        found[art.filename] = resolved_item
                        if art.role == "weights":
                            matched_weight_paths.append(resolved_item)
                        continue
                    matched_renamed: Path | None = None
                    if art.sha256 is not None and art.size_bytes > 0:
                        for disk_item in sorted(candidate_dir.iterdir()):
                            if (
                                disk_item.is_file()
                                and disk_item.stat().st_size == art.size_bytes
                                and verify_artifact_file(disk_item, art, require_sha256=True)
                            ):
                                matched_renamed = disk_item.resolve()
                                break
                    if matched_renamed is not None:
                        found[art.filename] = matched_renamed
                        if art.role == "weights":
                            matched_weight_paths.append(matched_renamed)
                    else:
                        ok = False
                        break
                if not ok:
                    continue

                for art in spec.artifacts:
                    if not art.required or art.role != "config":
                        continue
                    req_sha = spec.integrity_level == IntegrityLevel.SHA256
                    candidate_file = candidate_dir / art.filename
                    if verify_artifact_file(candidate_file, art, require_sha256=req_sha):
                        found[art.filename] = candidate_file.resolve()
                        continue
                    sibling_match: Path | None = None
                    if not req_sha:
                        for w_path in matched_weight_paths:
                            candidates_for_w = (
                                w_path.with_suffix(".yaml"),
                                w_path.with_suffix(".yml"),
                                Path(f"{w_path}.yaml"),
                                Path(f"{w_path}.yml"),
                            )
                            for sib in candidates_for_w:
                                if sib.is_file() and sib.stat().st_size > 0:
                                    sibling_match = sib.resolve()
                                    break
                            if sibling_match is not None:
                                break
                    if sibling_match is not None:
                        found[art.filename] = sibling_match
                        continue
                    yaml_candidates = [
                        p for p in sorted(candidate_dir.iterdir())
                        if p.is_file() and p.suffix.lower() in (".yaml", ".yml") and p.stat().st_size > 0
                    ]
                    if not req_sha and len(yaml_candidates) == 1:
                        found[art.filename] = yaml_candidates[0].resolve()
                    else:
                        ok = False
                        break
                if ok and found:
                    return found
        return None

    def inspect_weights_state(self, spec: ModelSpec, *, verify_sha256: bool = True) -> WeightsState:
        """Non-mutating local inspection of artifact readiness (never performs network calls)."""
        if spec.source == ModelSource.LOCAL:
            for art in spec.artifacts:
                if not art.required:
                    continue
                src = self._locate_local_artifact(spec, art)
                if src is None or not src.is_file():
                    return WeightsState.MISSING
                if not verify_artifact_file(src, art, require_sha256=True, check_hash=verify_sha256):
                    return WeightsState.CORRUPTED
            return WeightsState.PRESENT

        model_dir = self._safe_model_rev_dir(spec)
        ready_marker = model_dir / ".ready.json"
        partial_dir = model_dir / ".partial"
        req_sha = spec.integrity_level == IntegrityLevel.SHA256

        if ready_marker.is_file():
            all_valid = True
            for art in spec.artifacts:
                if not art.required:
                    continue
                path = self._safe_artifact_path(model_dir, art.filename)
                if not path.is_file():
                    all_valid = False
                    break
                if not verify_artifact_file(path, art, require_sha256=req_sha, check_hash=verify_sha256):
                    return WeightsState.CORRUPTED
            if all_valid:
                return WeightsState.PRESENT

        if partial_dir.is_dir():
            return WeightsState.PARTIAL

        if verify_sha256 and self._find_verified_legacy_artifacts(spec) is not None:
            return WeightsState.PRESENT

        for art in spec.artifacts:
            if art.required and self._safe_artifact_path(model_dir, art.filename).is_file():
                return WeightsState.PARTIAL
        return WeightsState.MISSING

    def resolve(
        self,
        spec: ModelSpec,
        *,
        offline_mode: bool,
        progress_cb: ProgressCallback | None = None,
    ) -> ResolvedArtifacts:
        """Resolves and verifies all required local artifact paths for spec."""
        if spec.source == ModelSource.LOCAL:
            return self._resolve_local_model(spec)
        return self._resolve_managed_builtin(spec, offline_mode=offline_mode, progress_cb=progress_cb)

    @staticmethod
    def _is_managed_local_copy(spec: ModelSpec, src_path: Path) -> bool:
        try:
            resolved = src_path.resolve()
            return (
                resolved.parent.name == spec.revision
                and resolved.parent.parent.name == spec.id
                and resolved.parent.parent.parent.name == "custom_models"
            )
        except OSError:
            return False

    def _locate_local_artifact(self, spec: ModelSpec, art: ArtifactSpec) -> Path | None:
        for url in art.urls:
            candidate = _resolve_local_source_path(url)
            if candidate.is_file():
                return candidate
        custom_path = self.managed_root.parent / "custom_models" / spec.id / spec.revision / art.filename
        if custom_path.is_file():
            return custom_path
        return None

    def _resolve_local_model(self, spec: ModelSpec) -> ResolvedArtifacts:
        """Verifies local models; for reference policy, caches verified bytes without collision across configs."""
        if spec.integrity_level != IntegrityLevel.SHA256:
            raise ArtifactError(
                "MISSING_ARTIFACT_HASH",
                f"Local model {spec.id!r} requires integrity_level='sha256'",
                recoverable=False,
            )

        _ = validate_safe_path_token(spec.revision, "revision")
        _ = validate_model_id(spec.id)
        cache_key = f"{spec.id}__{spec.spec_digest()[:16]}"
        verified_dir = (self.managed_root / "local_verified_cache" / cache_key).resolve()
        if not verified_dir.is_relative_to(self.managed_root):
            raise ArtifactError("UNSAFE_PATH_TOKEN", f"Verified cache escapes managed_root: {verified_dir}", recoverable=False)

        resolved_paths: dict[str, Path] = {}
        partial_lock = verified_dir / ".partial.lock"
        partial_dir = verified_dir / ".partial"

        for art in spec.artifacts:
            if not art.required:
                continue
            if art.sha256 is None or art.size_bytes <= 0:
                raise ArtifactError(
                    "MISSING_ARTIFACT_HASH",
                    f"Local artifact {art.filename!r} missing required sha256 or size_bytes",
                    recoverable=False,
                )

            src_path = self._locate_local_artifact(spec, art)
            if src_path is None or not src_path.is_file():
                raise ArtifactError(
                    "LOCAL_ARTIFACT_MODIFIED",
                    f"Local artifact missing: {art.filename}",
                    recoverable=False,
                )

            # Managed copies inside custom_models/ already reside in app-owned storage; verify in-place without extra duplication.
            if self._is_managed_local_copy(spec, src_path):
                if not verify_artifact_file(src_path, art, require_sha256=True):
                    raise ArtifactError(
                        "LOCAL_ARTIFACT_MODIFIED",
                        f"Managed local artifact {art.filename!r} failed SHA-256 check",
                        recoverable=False,
                    )
                resolved_paths[art.filename] = src_path.resolve()
                continue

            # Reference policy: verify source SHA-256 first, then reuse or atomically populate collision-free cache copy.
            if not verify_artifact_file(src_path, art, require_sha256=True):
                raise ArtifactError(
                    "LOCAL_ARTIFACT_MODIFIED",
                    f"Local artifact {art.filename!r} checksum mismatch (expected {art.sha256})",
                    recoverable=False,
                )

            verified_dir.mkdir(parents=True, exist_ok=True)
            dest_path = self._safe_artifact_path(verified_dir, art.filename)
            with ExclusiveFileLock(partial_lock, timeout_sec=30.0):
                if verify_artifact_file(dest_path, art, require_sha256=True):
                    resolved_paths[art.filename] = dest_path
                    continue

                partial_dir.mkdir(parents=True, exist_ok=True)
                part_path = partial_dir / f"{art.filename}.part"
                try:
                    with src_path.open("rb") as src_f, part_path.open("wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f, length=_HASH_CHUNK_BYTES)
                        dst_f.flush()
                        os.fsync(dst_f.fileno())
                    copied_size, copied_sha = compute_file_digest(part_path)
                    if copied_size != art.size_bytes or copied_sha != art.sha256:
                        with contextlib.suppress(OSError):
                            part_path.unlink(missing_ok=True)
                        raise ArtifactError(
                            "LOCAL_ARTIFACT_MODIFIED",
                            f"Local artifact {art.filename!r} changed during copy (expected {art.sha256}, got {copied_sha})",
                            recoverable=False,
                        )
                    os.replace(part_path, dest_path)
                    resolved_paths[art.filename] = dest_path
                except ArtifactError:
                    raise
                except OSError as exc:
                    with contextlib.suppress(OSError):
                        part_path.unlink(missing_ok=True)
                    raise ArtifactError(
                        "LOCAL_ARTIFACT_MODIFIED",
                        f"Failed to verify local artifact {art.filename!r}: {exc}",
                        recoverable=False,
                    ) from exc

        return self._build_resolved(spec, resolved_paths)

    def _resolve_managed_builtin(
        self,
        spec: ModelSpec,
        *,
        offline_mode: bool,
        progress_cb: ProgressCallback | None,
    ) -> ResolvedArtifacts:
        model_dir = self._safe_model_rev_dir(spec)
        ready_marker = model_dir / ".ready.json"
        req_sha = spec.integrity_level == IntegrityLevel.SHA256

        # 1. Check managed store if .ready.json exists
        if ready_marker.is_file() and self._is_ready_marker_valid(ready_marker, spec):
            existing: dict[str, Path] = {}
            all_valid = True
            for art in spec.artifacts:
                if not art.required:
                    continue
                target_path = self._safe_artifact_path(model_dir, art.filename)
                if verify_artifact_file(target_path, art, require_sha256=req_sha):
                    existing[art.filename] = target_path
                else:
                    all_valid = False
                    if not offline_mode:
                        with contextlib.suppress(OSError):
                            target_path.unlink(missing_ok=True)
            if all_valid:
                return self._build_resolved(spec, existing)
            if not offline_mode:
                with contextlib.suppress(OSError):
                    ready_marker.unlink(missing_ok=True)

        # 2. Check legacy cache (only accept verified size + sha256; never delete mismatching legacy files)
        legacy_found = self._find_verified_legacy_artifacts(spec)
        if legacy_found is not None:
            return self._build_resolved(spec, legacy_found)

        # 3. Forbid any network call in offline mode
        if offline_mode:
            raise ArtifactError(
                "ARTIFACT_OFFLINE_MISSING",
                f"Model {spec.id!r} artifacts not present locally while offline_mode=True",
                recoverable=True,
            )

        # 4. Acquire OS download + partial locks, download into .partial, verify hash, commit .ready.json
        model_dir.mkdir(parents=True, exist_ok=True)
        download_lock = model_dir / ".download.lock"
        partial_lock = model_dir / ".partial.lock"
        partial_dir = model_dir / ".partial"

        with ExclusiveFileLock(download_lock, timeout_sec=300.0), ExclusiveFileLock(partial_lock, timeout_sec=60.0):
            # Double-check after acquiring lock in case another process just completed the download
            if ready_marker.is_file() and self._is_ready_marker_valid(ready_marker, spec):
                checked: dict[str, Path] = {}
                if all(
                    verify_artifact_file(
                        self._safe_artifact_path(model_dir, a.filename),
                        a,
                        require_sha256=req_sha,
                    )
                    for a in spec.artifacts
                    if a.required
                ):
                    for a in spec.artifacts:
                        if a.required:
                            checked[a.filename] = self._safe_artifact_path(model_dir, a.filename)
                    return self._build_resolved(spec, checked)

            partial_dir.mkdir(parents=True, exist_ok=True)
            resolved_paths: dict[str, Path] = {}

            for art in spec.artifacts:
                if not art.required:
                    continue
                target_path = self._safe_artifact_path(model_dir, art.filename)
                if verify_artifact_file(target_path, art, require_sha256=req_sha):
                    resolved_paths[art.filename] = target_path
                    continue
                if target_path.exists():
                    with contextlib.suppress(OSError):
                        target_path.unlink(missing_ok=True)

                part_path = partial_dir / f"{art.filename}.part"
                self._downloader(art.urls, part_path, progress_cb)
                if not verify_artifact_file(part_path, art, require_sha256=req_sha):
                    with contextlib.suppress(OSError):
                        part_path.unlink(missing_ok=True)
                    raise ArtifactError(
                        "CORRUPT_ARTIFACT",
                        f"Downloaded artifact {art.filename!r} failed size/SHA-256 verification",
                        recoverable=True,
                    )
                os.replace(part_path, target_path)
                resolved_paths[art.filename] = target_path

            marker_payload = {
                "schema_version": 1,
                "model_id": spec.id,
                "revision": spec.revision,
                "spec_digest": spec.spec_digest(),
                "committed_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            }
            marker_part = partial_dir / ".ready.json.part"
            with marker_part.open("w", encoding="utf-8") as mf:
                _ = mf.write(json.dumps(marker_payload, indent=2))
                mf.flush()
                os.fsync(mf.fileno())
            os.replace(marker_part, ready_marker)
            shutil.rmtree(partial_dir, ignore_errors=True)
            return self._build_resolved(spec, resolved_paths)

    @staticmethod
    def _is_ready_marker_valid(ready_marker: Path, spec: ModelSpec) -> bool:
        try:
            raw: object = json.loads(ready_marker.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(raw, dict):
            return False
        d = cast(dict[str, object], raw)
        return (
            d.get("schema_version") == 1
            and d.get("model_id") == spec.id
            and d.get("revision") == spec.revision
            and d.get("spec_digest") == spec.spec_digest()
        )
