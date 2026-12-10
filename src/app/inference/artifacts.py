from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, cast, final

from app.core.logging import get_logger
from app.core.paths import get_models_dir, run_external_python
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
# Startup cleanup keeps recent .partial dirs so interrupted downloads can resume via HTTP Range.
STALE_PARTIAL_AGE_SEC = 7 * 24 * 3600
DISK_SPACE_MARGIN_BYTES = 256 * 1024 * 1024
_LOCK_FILE_NAMES = frozenset({".download.lock", ".partial.lock", ".ready.json"})

MirrorPreference = Literal["auto", "huggingface", "modelscope"]
MIRROR_CHOICES: tuple[MirrorPreference, ...] = ("auto", "huggingface", "modelscope")
_MIRROR_HOST_TOKENS: dict[str, str] = {"huggingface": "huggingface", "modelscope": "modelscope"}

DownloaderFn = Callable[[Sequence[str], Path, ProgressCallback | None], None]

StorageLocation = Literal["managed", "legacy", "local_copy", "local_ref", "none"]


@dataclass(frozen=True, slots=True)
class ModelStorageDetail:
    weights_state: WeightsState
    location: StorageLocation
    managed_bytes: int
    legacy_path: Path | None = None


class IntegrityStatus(StrEnum):
    OK = "ok"
    CORRUPTED = "corrupted"
    PARTIAL = "partial"
    UNVERIFIABLE = "unverifiable"
    MISSING = "missing"


ArtifactCheckStatus = Literal["ok", "corrupted", "missing", "unverified"]


@dataclass(frozen=True, slots=True)
class ArtifactCheck:
    filename: str
    role: str
    status: ArtifactCheckStatus
    detail: str = ""


@dataclass(frozen=True, slots=True)
class IntegrityReport:
    """OK: all hashed artifacts match. UNVERIFIABLE: hashed ones match, some have no SHA-256 (size/parse only).
    CORRUPTED: hash/size mismatch. PARTIAL: some required artifacts missing. MISSING: nothing on disk."""

    status: IntegrityStatus
    location: StorageLocation
    checks: tuple[ArtifactCheck, ...]
    bytes_hashed: int = 0


@dataclass(frozen=True, slots=True)
class OrphanCacheEntry:
    path: Path
    size_bytes: int
    label: str


_YAML_VERIFY_SCRIPT = (
    "import json, sys, pathlib\n"
    "try:\n"
    "    import yaml\n"
    "except ModuleNotFoundError:\n"
    "    print(json.dumps({'ok': True, 'detail': 'no SHA-256 in catalog; size checked (YAML parser unavailable)'}))\n"
    "    sys.exit(0)\n"
    "class _L(yaml.SafeLoader): pass\n"
    "_L.add_constructor('tag:yaml.org,2002:python/tuple', lambda l, n: tuple(l.construct_sequence(n)))\n"
    "try:\n"
    "    parsed = yaml.load(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'), Loader=_L)\n"
    "except Exception as exc:\n"
    "    print(json.dumps({'ok': False, 'detail': f'YAML parse error: {exc}'}))\n"
    "    sys.exit(0)\n"
    "if not isinstance(parsed, dict):\n"
    "    print(json.dumps({'ok': False, 'detail': 'config is not a YAML mapping'}))\n"
    "else:\n"
    "    print(json.dumps({'ok': True, 'detail': 'no SHA-256 in catalog; YAML parsed'}))\n"
)


def _verify_yaml_mapping(path: Path, *, python_exe: Path | None = None) -> tuple[bool, str]:
    """Parses a YAML config safely; falls back to external runtime or size-only unverified in thin GUI builds."""
    try:
        import yaml

        class _Loader(yaml.SafeLoader):
            pass

        _Loader.add_constructor(
            "tag:yaml.org,2002:python/tuple",
            lambda loader, node: tuple(loader.construct_sequence(cast(Any, node))),
        )
        parsed: object = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)  # SafeLoader + tuple
        if not isinstance(parsed, dict):
            return False, "config is not a YAML mapping"
        return True, "no SHA-256 in catalog; YAML parsed"
    except ModuleNotFoundError:
        try:
            proc = run_external_python(["-c", _YAML_VERIFY_SCRIPT, str(path)], python_exe=python_exe)
            if proc is not None and proc.returncode == 0 and proc.stdout.strip():
                data = cast(dict[str, object], json.loads(proc.stdout.strip().splitlines()[-1]))
                return bool(data.get("ok")), str(data.get("detail", "no SHA-256 in catalog; YAML parsed"))
        except Exception as exc:
            logger.debug("External YAML verification skipped for %s: %s", path.name, exc)
        return True, "no SHA-256 in catalog; size checked (YAML parser unavailable in GUI)"
    except Exception as exc:
        return False, f"YAML parse error: {exc}"


def order_urls_by_mirror(urls: Sequence[str], preference: MirrorPreference) -> tuple[str, ...]:
    """Puts URLs of the preferred mirror first while keeping the others as fallbacks."""
    token = _MIRROR_HOST_TOKENS.get(preference)
    if token is None:
        return tuple(urls)
    preferred = [u for u in urls if token in urllib.parse.urlparse(u).netloc.lower()]
    rest = [u for u in urls if u not in preferred]
    return (*preferred, *rest)


def _url_host(url: str) -> str:
    return urllib.parse.urlparse(url).netloc or url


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


def compute_file_digest_with_progress(
    path: Path,
    *,
    on_bytes: Callable[[int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[int, str]:
    """Like compute_file_digest, reporting hashed bytes and honouring cancellation between chunks."""
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise ArtifactError("VERIFY_CANCELLED", "Integrity check cancelled by user", recoverable=True)
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            hasher.update(chunk)
            if on_bytes is not None:
                on_bytes(len(chunk))
    return total, hasher.hexdigest()


def _write_stream_to_part(
    chunks: Iterable[bytes],
    total: int,
    dest_part: Path,
    progress_cb: ProgressCallback | None,
    cancel_event: threading.Event | None,
    *,
    resume_offset: int = 0,
    source_label: str = "",
) -> None:
    downloaded = resume_offset
    last_reported = -1
    suffix = f" via {source_label}" if source_label else ""
    with dest_part.open("ab" if resume_offset > 0 else "wb") as out_f:
        for chunk in chunks:
            if cancel_event is not None and cancel_event.is_set():
                raise ArtifactError("DOWNLOAD_CANCELLED", "Download cancelled by user", recoverable=True)
            if not chunk:
                continue
            _ = out_f.write(chunk)
            downloaded += len(chunk)
            if progress_cb is not None and (downloaded - last_reported >= 262144 or (total > 0 and downloaded >= total)):
                last_reported = downloaded
                if total > 0:
                    pct = max(0.0, min(1.0, downloaded / total))
                    mb_done = downloaded / (1024 * 1024)
                    mb_total = total / (1024 * 1024)
                    progress_cb("downloading", pct, f"{int(pct * 100)}% ({mb_done:.1f} / {mb_total:.1f} MB){suffix}")
                else:
                    mb_done = downloaded / (1024 * 1024)
                    progress_cb("downloading", 0.0, f"{mb_done:.1f} MB{suffix}")
        if cancel_event is not None and cancel_event.is_set():
            raise ArtifactError("DOWNLOAD_CANCELLED", "Download cancelled by user", recoverable=True)
        out_f.flush()
        os.fsync(out_f.fileno())


def _urllib_chunk_iter(resp: Any, chunk_size: int = 65536) -> Iterable[bytes]:
    while True:
        chunk = resp.read(chunk_size)
        if not chunk:
            break
        yield bytes(chunk)


def _default_http_downloader(
    urls: Sequence[str],
    dest_part: Path,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    if not urls:
        raise ArtifactError("ARTIFACT_DOWNLOAD_FAILED", "No download URLs provided", recoverable=True)

    try:
        import requests
    except ModuleNotFoundError:
        requests = None  # Thin frozen GUI builds omit requests; stdlib urllib handles HTTP cleanly.

    last_err: Exception | None = None
    dest_part.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        if cancel_event is not None and cancel_event.is_set():
            raise ArtifactError("DOWNLOAD_CANCELLED", "Download cancelled by user", recoverable=True)
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            last_err = ArtifactError("INVALID_DOWNLOAD_URL", f"Unsupported URL scheme: {parsed.scheme!r}", recoverable=False)
            continue
        # Resume: an existing .part (from an interrupted attempt or a failed mirror) is continued via Range.
        offset = dest_part.stat().st_size if dest_part.is_file() else 0
        headers = {"User-Agent": "BSRoFormerStudio/1.0"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
        host = _url_host(url)
        try:
            if requests is not None:
                with requests.get(url, stream=True, timeout=60, headers=headers) as resp:
                    if offset > 0 and resp.status_code == 416:
                        return  # Server says the range is past EOF: .part already holds the whole file.
                    resp.raise_for_status()
                    resumed = offset > 0 and resp.status_code == 206
                    length = int(resp.headers.get("content-length") or 0)
                    start = offset if resumed else 0
                    total = start + length if length > 0 else 0
                    _write_stream_to_part(
                        resp.iter_content(chunk_size=65536),
                        total,
                        dest_part,
                        progress_cb,
                        cancel_event,
                        resume_offset=start,
                        source_label=host,
                    )
            else:
                req = urllib.request.Request(url, headers=headers)
                try:
                    resp_cm = urllib.request.urlopen(req, timeout=60)  # scheme restricted to http/https above
                except urllib.error.HTTPError as http_exc:
                    if offset > 0 and http_exc.code == 416:
                        return
                    raise
                with resp_cm as resp:
                    status = int(getattr(resp, "status", 200) or 200)
                    resumed = offset > 0 and status == 206
                    length = int(resp.headers.get("Content-Length") or 0)
                    start = offset if resumed else 0
                    total = start + length if length > 0 else 0
                    _write_stream_to_part(
                        _urllib_chunk_iter(resp),
                        total,
                        dest_part,
                        progress_cb,
                        cancel_event,
                        resume_offset=start,
                        source_label=host,
                    )
            return
        except ArtifactError as exc:
            if exc.code == "DOWNLOAD_CANCELLED":
                with contextlib.suppress(OSError):
                    dest_part.unlink(missing_ok=True)
                raise
            last_err = exc
        except Exception as exc:
            # Keep the partial bytes: the next mirror (or a later retry) resumes from them.
            logger.warning("Download from %s failed (%s); trying next mirror if any", host, exc)
            last_err = exc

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
        self.mirror_preference: MirrorPreference = "auto"
        _ = self.cleanup_orphan_partials(min_age_sec=STALE_PARTIAL_AGE_SEC)

    def set_mirror_preference(self, preference: str) -> None:
        self.mirror_preference = preference if preference in MIRROR_CHOICES else "auto"

    @staticmethod
    def _newest_mtime(directory: Path) -> float:
        newest = 0.0
        with contextlib.suppress(OSError):
            newest = directory.stat().st_mtime
            for entry in directory.rglob("*"):
                with contextlib.suppress(OSError):
                    newest = max(newest, entry.stat().st_mtime)
        return newest

    def partial_download_bytes(self) -> int:
        """Bytes held by unfinished downloads (.partial dirs)."""
        if not self.managed_root.is_dir():
            return 0
        return sum(self._dir_content_bytes(p) for p in self.managed_root.rglob(".partial") if p.is_dir())

    def cleanup_orphan_partials(self, *, min_age_sec: float = 0.0) -> int:
        """Removes .partial directories not locked by a live process and untouched for at least min_age_sec."""
        if not self.managed_root.is_dir():
            return 0
        cleaned = 0
        now = time.time()
        for partial_dir in list(self.managed_root.rglob(".partial")):
            if not partial_dir.is_dir():
                continue
            if min_age_sec > 0.0 and now - self._newest_mtime(partial_dir) < min_age_sec:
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

    def inspect_storage_detail(self, spec: ModelSpec, *, verify_sha256: bool = False) -> ModelStorageDetail:
        """Inspects weights readiness, storage location, and managed disk footprint without network I/O."""
        if spec.source == ModelSource.LOCAL:
            for art in spec.artifacts:
                if not art.required:
                    continue
                src = self._locate_local_artifact(spec, art)
                if src is None or not src.is_file():
                    return ModelStorageDetail(WeightsState.MISSING, "none", 0)
                if not verify_artifact_file(src, art, require_sha256=True, check_hash=verify_sha256):
                    return ModelStorageDetail(WeightsState.CORRUPTED, "local_ref", 0)
            first_src = self._locate_local_artifact(spec, spec.artifacts[0])
            is_copy = first_src is not None and self._is_managed_local_copy(spec, first_src)
            total = sum(
                p.stat().st_size
                for a in spec.artifacts
                if a.required
                for p in (self._locate_local_artifact(spec, a),)
                if p is not None and p.is_file()
            ) if is_copy else 0
            return ModelStorageDetail(
                WeightsState.PRESENT,
                "local_copy" if is_copy else "local_ref",
                total,
            )

        model_dir = self._safe_model_rev_dir(spec)
        ready_marker = model_dir / ".ready.json"
        partial_dir = model_dir / ".partial"
        req_sha = spec.integrity_level == IntegrityLevel.SHA256
        managed_bytes = self._dir_content_bytes(model_dir)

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
                    return ModelStorageDetail(WeightsState.CORRUPTED, "managed", managed_bytes)
            if all_valid:
                return ModelStorageDetail(WeightsState.PRESENT, "managed", managed_bytes)

        if partial_dir.is_dir():
            return ModelStorageDetail(WeightsState.PARTIAL, "managed", managed_bytes)

        if verify_sha256:
            legacy = self._find_verified_legacy_artifacts(spec)
            if legacy is not None:
                first_legacy = next(iter(legacy.values()), None)
                return ModelStorageDetail(WeightsState.PRESENT, "legacy", 0, legacy_path=first_legacy)

        for art in spec.artifacts:
            if art.required and self._safe_artifact_path(model_dir, art.filename).is_file():
                return ModelStorageDetail(WeightsState.PARTIAL, "managed", managed_bytes)
        return ModelStorageDetail(WeightsState.MISSING, "none", managed_bytes)

    @staticmethod
    def _dir_content_bytes(directory: Path) -> int:
        if not directory.is_dir():
            return 0
        total = 0
        with contextlib.suppress(OSError):
            for entry in directory.rglob("*"):
                if entry.is_file() and entry.name not in _LOCK_FILE_NAMES:
                    total += entry.stat().st_size
        return total

    def find_orphan_caches(self, known_specs: Iterable[ModelSpec]) -> list[OrphanCacheEntry]:
        """Managed cache dirs no current spec owns (models dropped from the catalog, superseded revisions,
        stale local verification copies). Dirs whose download lock is held are skipped."""
        if not self.managed_root.is_dir():
            return []
        specs = list(known_specs)
        known_revs = {(s.backend_id, s.id, s.revision) for s in specs if s.source != ModelSource.LOCAL}
        known_models = {(b, m) for b, m, _r in known_revs}
        known_local_keys = {f"{s.id}__{s.spec_digest()[:16]}" for s in specs if s.source == ModelSource.LOCAL}
        orphans: list[OrphanCacheEntry] = []

        def _add(path: Path, label: str) -> None:
            # Only probe lock files that already exist, so scanning never creates files in orphan dirs.
            for lock_file in path.rglob("*.lock"):
                with nonblocking_lock(lock_file) as locked:
                    if not locked:
                        return
            size = self._dir_content_bytes(path)
            orphans.append(OrphanCacheEntry(path=path, size_bytes=size, label=label))

        for backend_dir in sorted(p for p in self.managed_root.iterdir() if p.is_dir()):
            if backend_dir.name == "local_verified_cache":
                for cache_dir in sorted(p for p in backend_dir.iterdir() if p.is_dir()):
                    if cache_dir.name not in known_local_keys:
                        _add(cache_dir, f"local_verified_cache/{cache_dir.name}")
                continue
            for model_dir in sorted(p for p in backend_dir.iterdir() if p.is_dir()):
                if (backend_dir.name, model_dir.name) not in known_models:
                    _add(model_dir, f"{backend_dir.name}/{model_dir.name}")
                    continue
                for rev_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
                    if (backend_dir.name, model_dir.name, rev_dir.name) not in known_revs:
                        _add(rev_dir, f"{backend_dir.name}/{model_dir.name}/{rev_dir.name}")
        return orphans

    def delete_orphan_caches(self, entries: Iterable[OrphanCacheEntry]) -> int:
        """Deletes the given orphan dirs (must stay inside managed_root); returns freed bytes."""
        freed = 0
        for entry in entries:
            target = entry.path.resolve()
            if target == self.managed_root or not target.is_relative_to(self.managed_root) or not target.is_dir():
                continue
            size = self._dir_content_bytes(target)
            shutil.rmtree(target, ignore_errors=True)
            if not target.exists():
                freed += size
                parent = target.parent
                while parent != self.managed_root and parent.is_relative_to(self.managed_root):
                    try:
                        parent.rmdir()
                    except OSError:
                        break
                    parent = parent.parent
        return freed

    def pending_download_bytes(self, spec: ModelSpec) -> int:
        """Bytes still to fetch for spec (catalog sizes minus finished files and resumable .part data)."""
        if spec.source == ModelSource.LOCAL:
            return 0
        if self.inspect_storage_detail(spec, verify_sha256=False).weights_state == WeightsState.PRESENT:
            return 0
        model_dir = self._safe_model_rev_dir(spec)
        remaining = 0
        for art in spec.artifacts:
            if not art.required or art.size_bytes <= 0:
                continue
            target = model_dir / art.filename
            if target.is_file() and target.stat().st_size == art.size_bytes:
                continue
            part = model_dir / ".partial" / f"{art.filename}.part"
            have = part.stat().st_size if part.is_file() else 0
            remaining += max(0, art.size_bytes - have)
        return remaining

    def fetch_small_file(
        self,
        urls: Sequence[str],
        dest: Path,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        """Downloads an unhashed auxiliary file (e.g. a candidate YAML config) atomically to dest."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(f"{dest.name}.part")
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
        ordered = order_urls_by_mirror(urls, self.mirror_preference)
        if self._downloader is _default_http_downloader:
            _default_http_downloader(ordered, part, None, cancel_event=cancel_event)
        else:
            self._downloader(ordered, part, None)
        if not part.is_file() or part.stat().st_size == 0:
            raise ArtifactError("ARTIFACT_DOWNLOAD_FAILED", f"Empty download for {dest.name}", recoverable=True)
        os.replace(part, dest)
        return dest

    def free_disk_bytes(self) -> int:
        self.managed_root.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(self.managed_root).free

    def ensure_disk_space(self, required_bytes: int) -> None:
        free = self.free_disk_bytes()
        if required_bytes > 0 and free < required_bytes + DISK_SPACE_MARGIN_BYTES:
            raise ArtifactError(
                "INSUFFICIENT_DISK_SPACE",
                f"Not enough free disk space: need {required_bytes / 1024**3:.2f} GB "
                f"(+{DISK_SPACE_MARGIN_BYTES / 1024**2:.0f} MB margin), have {free / 1024**3:.2f} GB",
                recoverable=True,
            )

    def _locate_for_verify(self, spec: ModelSpec) -> tuple[StorageLocation, dict[str, Path], bool]:
        """Returns (location, filename->path for files present, has_partial_dir)."""
        if spec.source == ModelSource.LOCAL:
            found: dict[str, Path] = {}
            is_copy = False
            for art in spec.artifacts:
                src = self._locate_local_artifact(spec, art)
                if src is not None and src.is_file():
                    found[art.filename] = src
                    is_copy = is_copy or self._is_managed_local_copy(spec, src)
            return ("local_copy" if is_copy else "local_ref"), found, False
        model_dir = self._safe_model_rev_dir(spec)
        managed: dict[str, Path] = {}
        for art in spec.artifacts:
            path = self._safe_artifact_path(model_dir, art.filename)
            if path.is_file():
                managed[art.filename] = path
        has_partial = (model_dir / ".partial").is_dir()
        if managed or has_partial:
            return "managed", managed, has_partial
        legacy = self._find_verified_legacy_artifacts(spec)
        if legacy is not None:
            return "legacy", legacy, False
        return "none", {}, False

    def verify_integrity(
        self,
        spec: ModelSpec,
        *,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> IntegrityReport:
        """Full on-demand check: size + SHA-256 for hashed artifacts; size/YAML parse for unhashed configs."""
        location, files, has_partial = self._locate_for_verify(spec)
        required = [a for a in spec.artifacts if a.required]
        total_bytes = sum(files[a.filename].stat().st_size for a in required if a.filename in files and a.sha256)
        hashed = 0

        def _on_bytes(n: int) -> None:
            nonlocal hashed
            hashed += n
            if progress_cb is not None and total_bytes > 0:
                pct = min(1.0, hashed / total_bytes)
                progress_cb("verifying", pct, f"{int(pct * 100)}% ({hashed / 1024**2:.0f} / {total_bytes / 1024**2:.0f} MB)")

        checks: list[ArtifactCheck] = []
        for art in required:
            path = files.get(art.filename)
            if path is None or not path.is_file():
                checks.append(ArtifactCheck(art.filename, art.role, "missing"))
                continue
            size = path.stat().st_size
            if size <= 0 or (art.size_bytes > 0 and size != art.size_bytes):
                checks.append(ArtifactCheck(art.filename, art.role, "corrupted", f"size {size} != {art.size_bytes}"))
                continue
            if art.sha256 is not None:
                _, digest = compute_file_digest_with_progress(path, on_bytes=_on_bytes, cancel_event=cancel_event)
                if digest != art.sha256:
                    checks.append(ArtifactCheck(art.filename, art.role, "corrupted", "SHA-256 mismatch"))
                else:
                    checks.append(ArtifactCheck(art.filename, art.role, "ok"))
                continue
            detail = "no SHA-256 in catalog; size checked"
            if art.role == "config" and path.suffix.lower() in (".yaml", ".yml"):
                ok, yaml_detail = _verify_yaml_mapping(path)
                if not ok:
                    checks.append(ArtifactCheck(art.filename, art.role, "corrupted", yaml_detail))
                    continue
                detail = yaml_detail
            checks.append(ArtifactCheck(art.filename, art.role, "unverified", detail))

        statuses = {c.status for c in checks}
        if "corrupted" in statuses:
            status = IntegrityStatus.CORRUPTED
        elif "missing" in statuses:
            status = IntegrityStatus.PARTIAL if (statuses - {"missing"} or has_partial) else IntegrityStatus.MISSING
        elif "unverified" in statuses:
            status = IntegrityStatus.UNVERIFIABLE
        else:
            status = IntegrityStatus.OK
        return IntegrityReport(status=status, location=location, checks=tuple(checks), bytes_hashed=hashed)

    def managed_cache_bytes(self) -> int:
        """Returns total bytes currently stored inside managed artifact_store."""
        return self._dir_content_bytes(self.managed_root)

    def delete_managed_artifacts(self, spec: ModelSpec) -> int:
        """Deletes managed artifact_store cache for spec without touching legacy or local reference files."""
        if spec.source == ModelSource.LOCAL:
            raise ArtifactError(
                "INVALID_DELETE_TARGET",
                "Use LocalModelStore.remove_model() to remove local models.",
                recoverable=False,
            )
        model_dir = self._safe_model_rev_dir(spec)
        if not model_dir.is_dir():
            return 0

        download_lock = model_dir / ".download.lock"
        freed_bytes = 0
        with nonblocking_lock(download_lock) as locked:
            if not locked:
                raise ArtifactError(
                    "ARTIFACT_IN_USE",
                    f"Model {spec.id!r} artifacts are currently in use by an active download or task.",
                    recoverable=True,
                )
            for child in list(model_dir.iterdir()):
                if child.name == ".download.lock":
                    continue
                if child.is_dir():
                    freed_bytes += self._dir_content_bytes(child)
                    shutil.rmtree(child, ignore_errors=False)
                else:
                    if child.name not in (".partial.lock", ".ready.json"):
                        with contextlib.suppress(OSError):
                            freed_bytes += child.stat().st_size
                    child.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            download_lock.unlink(missing_ok=True)
        # Prune empty revision/model/backend parent dirs up to managed_root
        cur = model_dir
        while cur != self.managed_root and cur.is_relative_to(self.managed_root):
            try:
                cur.rmdir()
            except OSError:
                break
            cur = cur.parent
        return freed_bytes

    def inspect_weights_state(self, spec: ModelSpec, *, verify_sha256: bool = True) -> WeightsState:
        """Non-mutating local inspection of artifact readiness (never performs network calls)."""
        return self.inspect_storage_detail(spec, verify_sha256=verify_sha256).weights_state

    def resolve(
        self,
        spec: ModelSpec,
        *,
        offline_mode: bool,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ResolvedArtifacts:
        """Resolves and verifies all required local artifact paths for spec."""
        if spec.source == ModelSource.LOCAL:
            return self._resolve_local_model(spec)
        return self._resolve_managed_builtin(
            spec,
            offline_mode=offline_mode,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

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
        cancel_event: threading.Event | None = None,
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
                if cancel_event is not None and cancel_event.is_set():
                    raise ArtifactError("DOWNLOAD_CANCELLED", "Download cancelled by user", recoverable=True)
                target_path = self._safe_artifact_path(model_dir, art.filename)
                if verify_artifact_file(target_path, art, require_sha256=req_sha):
                    resolved_paths[art.filename] = target_path
                    continue
                if target_path.exists():
                    with contextlib.suppress(OSError):
                        target_path.unlink(missing_ok=True)

                part_path = partial_dir / f"{art.filename}.part"
                if art.size_bytes > 0 and part_path.is_file() and part_path.stat().st_size > art.size_bytes:
                    with contextlib.suppress(OSError):
                        part_path.unlink(missing_ok=True)
                ordered_urls = order_urls_by_mirror(art.urls, self.mirror_preference)
                try:
                    already_complete = (
                        art.size_bytes > 0 and part_path.is_file() and part_path.stat().st_size == art.size_bytes
                    )
                    if already_complete:
                        pass  # Resumed .part already holds every byte; verified below.
                    elif self._downloader is _default_http_downloader:
                        _default_http_downloader(ordered_urls, part_path, progress_cb, cancel_event=cancel_event)
                    else:
                        self._downloader(ordered_urls, part_path, progress_cb)
                    if cancel_event is not None and cancel_event.is_set():
                        raise ArtifactError("DOWNLOAD_CANCELLED", "Download cancelled by user", recoverable=True)
                except ArtifactError as exc:
                    if exc.code == "DOWNLOAD_CANCELLED":
                        with contextlib.suppress(OSError):
                            part_path.unlink(missing_ok=True)
                        shutil.rmtree(partial_dir, ignore_errors=True)
                    # Network failures keep .part so the next attempt resumes instead of restarting.
                    raise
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
