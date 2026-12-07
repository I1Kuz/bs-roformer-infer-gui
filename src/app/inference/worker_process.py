# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownParameterType=false
# pyright: reportMissingImports=false, reportOptionalMemberAccess=false
#
# Rationale: torch, numpy, yaml, soundfile and ml_collections are runtime-only
# dependencies installed in the portable Python runtime, not in the dev venv.
# Suppressing import and unknown-type rules file-wide avoids noise while keeping
# all structural and logic checks active.
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import logging
import os
import re
import shutil
import subprocess as sp
import sys
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast, final

# Ensure src/ is in sys.path so 'app.*' imports work across all Python runtimes
_src_dir = Path(__file__).resolve().parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from app.core.validation import ContractValidationError
from app.inference.contracts import (
    PROTOCOL_VERSION,
    ErrorDetail,
    ExportedFileInfo,
    InferDoneEventPayload,
    InferStartEventPayload,
    InputFingerprint,
    JobRequestSnapshot,
    JobResult,
    LoadCommandPayload,
    LoadResponseData,
    ModelLoadedEventPayload,
    ModelLoadingEventPayload,
    ProgressEventPayload,
    PublishManifest,
    ReadyEventPayload,
    SessionKey,
    StageEventPayload,
    compute_result_compat_digest,
    validate_ipc_envelope,
)
from app.inference.file_lock import ExclusiveFileLock
from app.inference.protocol import AudioExportFormat, WorkerCommand, WorkerEventType
from app.models.contracts import SCHEMA_VERSION

# Ensure ffmpeg.exe (which sits next to python.exe) is in PATH
os.environ["PATH"] += os.pathsep + os.path.dirname(sys.executable)


# ---------------------------------------------------------------------------
# Structured error carrier
# ---------------------------------------------------------------------------


class WorkerTaskError(RuntimeError):
    def __init__(self, code: str, message: str, *, recoverable: bool = True) -> None:
        super().__init__(message)
        self.code: str = code
        self.message: str = message
        self.recoverable: bool = recoverable


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


@dataclass
class SessionState:
    """Holds all mutable state for a single worker serve session."""

    generation_id: int = 0
    model: Any = None
    config: Any = None
    device: Any = None
    resolved_device: str = "cpu"
    vram_limit: float = 0.0
    session_key: SessionKey | None = None
    backend_runtime_version: str = "0.0.0"

    @property
    def is_loaded(self) -> bool:
        return (
            self.model is not None
            and self.config is not None
            and self.device is not None
            and self.session_key is not None
        )


def _get_backend_runtime_version(backend_id: str) -> str:
    pkg_map = {
        "bs_roformer_infer": "bs-roformer-infer",
        "demucs_infer": "demucs-infer",
        "openunmix_native": "openunmix",
        "pymss_core": "pymss-core",
    }
    pkg = pkg_map.get(backend_id, backend_id)
    try:
        return importlib.metadata.version(pkg)
    except Exception:
        return "0.0.0"


def _probe_backends() -> tuple[tuple[str, ...], dict[str, str]]:
    """Lightweight backend module presence check (no torch import or weights load)."""
    probes = (
        ("bs_roformer_infer", "bs_roformer"),
        ("demucs_infer", "demucs_infer"),
        ("openunmix_native", "openunmix"),
        ("pymss_core", "pymss_core"),
    )
    available: list[str] = []
    unavailable: dict[str, str] = {}
    for backend_id, mod_name in probes:
        try:
            spec = importlib.util.find_spec(mod_name)
        except Exception as exc:
            unavailable[backend_id] = f"{type(exc).__name__}: {exc}"
            continue
        if spec is not None:
            available.append(backend_id)
        else:
            unavailable[backend_id] = f"ModuleNotFoundError: No module named '{mod_name}'"
    return tuple(available), unavailable


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _get_hop_length(config: Any) -> int:
    """Extracts the STFT hop length from a model config dict."""
    if hasattr(config, "model") and hasattr(config.model, "stft_hop_length"):
        return int(config.model.stft_hop_length)
    if hasattr(config, "audio") and hasattr(config.audio, "hop_length"):
        return int(config.audio.hop_length)
    if hasattr(config, "model") and hasattr(config.model, "hop_length"):
        return int(config.model.hop_length)
    if hasattr(config, "inference") and hasattr(config.inference, "hop_length"):
        return int(config.inference.hop_length)
    return 512


def _get_native_chunk_size(config: Any, hop: int) -> int:
    """Returns the native chunk size from config, rounded to a hop boundary."""
    native = 588800
    if hasattr(config, "inference") and hasattr(config.inference, "chunk_size") and config.inference.chunk_size:
        native = int(config.inference.chunk_size)
    elif hasattr(config, "audio") and hasattr(config.audio, "chunk_size") and config.audio.chunk_size:
        native = int(config.audio.chunk_size)
    return (native // hop) * hop


def _resolve_chunk_size(config: Any, preset: str, vram_limit: float) -> int:
    """Resolves the effective chunk size from a preset string and available VRAM."""
    import torch

    hop = _get_hop_length(config)
    native = _get_native_chunk_size(config, hop)

    preset_sizes = {
        "Small": 352800,
        "Medium": 470400,
        "Big": native,
        "Huge": 705600,
    }

    norm = preset.strip().lower()
    for key, samples in preset_sizes.items():
        if norm.startswith(key.lower()):
            target = samples if samples > 0 else native
            return (target // hop) * hop

    chunk = native
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory
        gb = total_memory / (1024**3)
        if 0 < vram_limit < gb:
            gb = float(vram_limit)
        if gb < 4.0:
            chunk = (352800 // hop) * hop
        elif gb < 5.5:
            chunk = (470400 // hop) * hop
        else:
            chunk = native
    return chunk


def _resolve_chunk_size_and_preset(config: Any, preset: str, vram_limit: float) -> tuple[int, str]:
    """Resolves effective chunk samples and normalized preset name."""
    hop = _get_hop_length(config)
    native = _get_native_chunk_size(config, hop)
    chunk = _resolve_chunk_size(config, preset, vram_limit)
    norm = preset.strip().lower()
    if norm in ("small", "medium", "big", "huge"):
        return chunk, norm
    if chunk == (352800 // hop) * hop:
        return chunk, "small"
    if chunk == (470400 // hop) * hop:
        return chunk, "medium"
    if chunk == native:
        return chunk, "big"
    return chunk, "big"


# ---------------------------------------------------------------------------
# Progress stream — intercepts stderr/stdout of inference libraries
# ---------------------------------------------------------------------------


@final
class ProgressStream:
    """Wraps a stream and translates progress lines into validated IPC v1 events on real_stdout."""

    def __init__(self, original_stream: Any, real_stdout: Any, generation_id: int) -> None:
        self.original_stream: Any = original_stream
        self.real_stdout: Any = real_stdout
        self.generation_id: int = generation_id
        self.current_req_id: str | None = None
        self.current_job_id: str | None = None
        self.buf: str = ""
        self.total_time: float | None = None

    def set_context(self, req_id: str | None, job_id: str | None) -> None:
        self.current_req_id = req_id
        self.current_job_id = job_id
        self.total_time = None

    def write(self, text: str) -> None:
        safe_text = text.replace("\r", "\n")
        _ = self.original_stream.write(safe_text)
        _ = self.original_stream.flush()

        self.buf += text
        lines = re.split(r"[\r\n]+", self.buf)
        self.buf = lines[-1]

        for line in lines[:-1]:
            self._parse_line(line.strip())

        if self.buf.strip() and ("Estimated" in self.buf or "%" in self.buf):
            self._parse_line(self.buf.strip())
            self.buf = ""

    def _emit_v1(self, event: str, payload: dict[str, object]) -> None:
        if self.current_req_id is None or self.current_job_id is None:
            return
        msg: dict[str, object] = {
            "protocol_version": PROTOCOL_VERSION,
            "generation_id": self.generation_id,
            "req_id": self.current_req_id,
            "job_id": self.current_job_id,
            "event": event,
            "payload": payload,
        }
        _ = self.real_stdout.write(json.dumps(msg, allow_nan=False) + "\n")
        _ = self.real_stdout.flush()

    def _parse_line(self, line: str) -> None:
        if not line:
            return

        m = re.search(r"(\d+(?:\.\d+)?)\s*%", line)
        if m:
            val = max(0.0, min(1.0, float(m.group(1)) / 100.0))
            pl = ProgressEventPayload(stage="downloading", progress=val, text=f"{int(val * 100)}%")
            self._emit_v1(WorkerEventType.PROGRESS.value, pl.to_dict())
            return

        if "Estimated total processing time" in line:
            m_time = re.search(r"([\d\.]+)\s*seconds", line)
            if m_time:
                self.total_time = float(m_time.group(1))
                pl = ProgressEventPayload(stage="separating", progress=0.0, text="Starting...")
                self._emit_v1(WorkerEventType.PROGRESS.value, pl.to_dict())
            return

        if "Estimated time remaining" in line:
            m_time = re.search(r"([\d\.]+)\s*seconds", line)
            if m_time and self.total_time and self.total_time > 0:
                rem = float(m_time.group(1))
                val = max(0.0, min(1.0, (self.total_time - rem) / self.total_time))
                time_str = f"{int(rem // 60)}m {int(rem % 60)}s left" if rem > 60 else f"{rem:.1f}s left"
                pl = ProgressEventPayload(stage="separating", progress=val, text=time_str)
                self._emit_v1(WorkerEventType.PROGRESS.value, pl.to_dict())
            return

        if re.search(r"processing\s+(?:chunk|segment|track)", line, re.IGNORECASE):
            self._emit_v1(WorkerEventType.PROGRESS_TEXT.value, {"text": line})

    def flush(self) -> None:
        _ = self.original_stream.flush()


# ---------------------------------------------------------------------------
# Safe model wrapper — pads/trims model output to match the input chunk length
# ---------------------------------------------------------------------------


@final
class SafeModelWrapper:
    """Ensures the model output tensor along the time dimension matches the input chunk length."""

    def __init__(self, inner: Any) -> None:
        import torch

        self._inner: Any = inner
        self._torch = torch

    def __call__(self, part: Any, *args: Any, **kwargs: Any) -> Any:
        torch = self._torch
        expected_len = part.shape[-1]
        out = self._inner(part, *args, **kwargs)
        if isinstance(out, (list, tuple)):
            res = out[0]
            if torch.is_tensor(res):
                if res.shape[-1] < expected_len:
                    res = torch.nn.functional.pad(res, (0, expected_len - res.shape[-1]))
                elif res.shape[-1] > expected_len:
                    res = res[..., :expected_len]
            return (res, *out[1:])
        if torch.is_tensor(out):
            if out.shape[-1] < expected_len:
                out = torch.nn.functional.pad(out, (0, expected_len - out.shape[-1]))
            elif out.shape[-1] > expected_len:
                out = out[..., :expected_len]
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# ---------------------------------------------------------------------------
# IPC v1 emitters
# ---------------------------------------------------------------------------


def _emit_event(
    real_stdout: Any,
    *,
    generation_id: int,
    req_id: str | None,
    job_id: str | None,
    event: str,
    payload: dict[str, object],
) -> None:
    msg: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "generation_id": generation_id,
        "req_id": req_id,
        "job_id": job_id,
        "event": event,
        "payload": payload,
    }
    _ = validate_ipc_envelope(msg)
    _ = real_stdout.write(json.dumps(msg, allow_nan=False) + "\n")
    _ = real_stdout.flush()


def _reply_v1(
    real_stdout: Any,
    *,
    generation_id: int,
    req_id: str,
    response_for: str,
    job_id: str | None,
    status: str,
    data: object = None,
    error: ErrorDetail | None = None,
) -> None:
    msg: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "req_id": req_id,
        "generation_id": generation_id,
        "response_for": response_for,
        "status": status,
        "job_id": job_id,
        "data": data,
        "error": error.to_dict() if error is not None else None,
    }
    _ = validate_ipc_envelope(msg, expected_command=response_for)
    _ = real_stdout.write(json.dumps(msg, allow_nan=False) + "\n")
    _ = real_stdout.flush()


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def _resolve_bs_roformer_slug(payload: LoadCommandPayload) -> str:
    if payload.model_spec.legacy_ids:
        return payload.model_spec.legacy_ids[0]
    return payload.model_spec.id


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_offline_bs_roformer_assets(bs_slug: str, payload: LoadCommandPayload) -> tuple[Path, Path]:
    """Resolves complete cached (checkpoint, config) locally without ever calling network downloaders."""
    from bs_roformer.download import MODEL_REGISTRY, models_search_dirs

    try:
        entry = MODEL_REGISTRY.get(bs_slug)
    except Exception as exc:
        raise WorkerTaskError(
            "ARTIFACT_OFFLINE_MISSING",
            f"Model {payload.model_spec.id!r} ({bs_slug!r}) not found in registry while offline_mode=True",
            recoverable=True,
        ) from exc

    for base in models_search_dirs():
        model_dir = base / entry.slug
        ckpt_path = model_dir / entry.checkpoint
        config_path = model_dir / entry.config
        if not ckpt_path.is_file() or not config_path.is_file():
            continue
        if ckpt_path.stat().st_size <= 0 or config_path.stat().st_size <= 0:
            continue

        artifacts_ok = True
        for art in payload.model_spec.artifacts:
            if not art.required:
                continue
            if art.filename == "model.ckpt" and payload.model_spec.source.value == "backend_dynamic" and art.size_bytes == 0 and art.sha256 is None:
                continue
            art_path = model_dir / art.filename
            if not art_path.is_file():
                artifacts_ok = False
                break
            st_size = art_path.stat().st_size
            if st_size <= 0 or (art.size_bytes > 0 and st_size != art.size_bytes):
                artifacts_ok = False
                break
            if art.sha256 is not None and _file_sha256(art_path) != art.sha256:
                artifacts_ok = False
                break

        if artifacts_ok:
            return ckpt_path, config_path

    raise WorkerTaskError(
        "ARTIFACT_OFFLINE_MISSING",
        f"Complete local cache (checkpoint + config) missing for {payload.model_spec.id!r} while offline_mode=True",
        recoverable=True,
    )


def _handle_load(
    req: dict[str, object],
    real_stdout: Any,
    session: SessionState,
    progress_stream: ProgressStream,
) -> None:
    req_id = cast(str, req["req_id"])
    job_id = cast(str | None, req.get("job_id"))
    progress_stream.set_context(req_id, job_id)

    try:
        payload = LoadCommandPayload.from_dict(req.get("payload"))
        spec = payload.model_spec
        if spec.backend_id != "bs_roformer_infer":
            raise WorkerTaskError(
                "UNSUPPORTED_BACKEND",
                f"Worker Phase 2 only supports backend 'bs_roformer_infer', got {spec.backend_id!r}",
                recoverable=False,
            )

        import torch
        import yaml
        from bs_roformer import ensure_model_assets
        from bs_roformer.inference import SafeLoaderWithTuple
        from bs_roformer.utils import get_model_from_config
        from ml_collections import ConfigDict

        dev_req = payload.device_policy.requested_device.value
        if dev_req in ("auto", ""):
            torch_device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
            resolved_dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            if dev_req == "cuda" and not torch.cuda.is_available():
                raise WorkerTaskError("CUDA_UNAVAILABLE", "CUDA requested but not available on this host", recoverable=False)
            resolved_dev_str = "cuda:0" if dev_req == "cuda" else dev_req
            torch_device = torch.device(resolved_dev_str)

        vram_limit = float(payload.device_policy.vram_limit_gb)
        candidate_key = SessionKey.build(
            spec=spec,
            spec_digest=spec.spec_digest(),
            resolved_device=resolved_dev_str,
            vram_limit_gb=vram_limit,
            load_options=payload.load_options,
        )

        if session.is_loaded and session.session_key == candidate_key:
            _emit_event(
                real_stdout,
                generation_id=session.generation_id,
                req_id=req_id,
                job_id=job_id,
                event=WorkerEventType.MODEL_LOADED.value,
                payload=ModelLoadedEventPayload(
                    model_id=spec.id,
                    revision=spec.revision,
                    backend_id=spec.backend_id,
                    resolved_device=resolved_dev_str,
                    cache_hit=True,
                ).to_dict(),
            )
            _reply_v1(
                real_stdout,
                generation_id=session.generation_id,
                req_id=req_id,
                response_for="load",
                job_id=job_id,
                status="success",
                data=LoadResponseData(
                    model_id=spec.id,
                    revision=spec.revision,
                    backend_id=spec.backend_id,
                    resolved_device=resolved_dev_str,
                    backend_runtime_version=session.backend_runtime_version,
                    cache_hit=True,
                ).to_dict(),
            )
            return

        if vram_limit > 0 and torch.cuda.is_available():
            total_memory = torch.cuda.get_device_properties(0).total_memory
            limit_bytes = vram_limit * 1024 * 1024 * 1024
            if limit_bytes < total_memory:
                try:
                    torch.cuda.set_per_process_memory_fraction(limit_bytes / total_memory, 0)
                except Exception as exc:
                    logging.getLogger("worker").error("Failed to set VRAM limit: %s", exc)

        _emit_event(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            job_id=job_id,
            event=WorkerEventType.MODEL_LOADING.value,
            payload=ModelLoadingEventPayload(
                model_id=spec.id,
                revision=spec.revision,
                backend_id=spec.backend_id,
            ).to_dict(),
        )

        bs_slug = _resolve_bs_roformer_slug(payload)
        if payload.artifact_policy.offline_mode:
            ckpt_path, config_path = _resolve_offline_bs_roformer_assets(bs_slug, payload)
        else:
            ckpt_path, config_path = ensure_model_assets(bs_slug)

        with open(config_path, encoding="utf-8") as f:
            config = ConfigDict(cast(dict[str, Any], yaml.load(f, Loader=SafeLoaderWithTuple)))

        model = get_model_from_config("bs_roformer", config)

        try:
            try:
                state_dict = torch.load(ckpt_path, map_location=torch.device("cpu"), weights_only=True)
            except Exception:
                state_dict = torch.load(ckpt_path, map_location=torch.device("cpu"), weights_only=False)
            _ = model.load_state_dict(state_dict)
        except Exception as load_err:
            err_str = str(load_err).lower()
            if "zip archive" in err_str or "corrupt" in err_str or "invalid" in err_str:
                with contextlib.suppress(Exception):
                    os.remove(ckpt_path)
                raise WorkerTaskError(
                    "CORRUPT_ARTIFACT",
                    "Model file was corrupted (e.g. from an interrupted download) and has been deleted.",
                    recoverable=True,
                ) from load_err
            raise

        model = model.to(torch_device)
        _ = model.eval()

        runtime_ver = _get_backend_runtime_version(spec.backend_id)
        session.model = model
        session.config = config
        session.device = torch_device
        session.resolved_device = resolved_dev_str
        session.vram_limit = vram_limit
        session.session_key = candidate_key
        session.backend_runtime_version = runtime_ver

        _emit_event(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            job_id=job_id,
            event=WorkerEventType.MODEL_LOADED.value,
            payload=ModelLoadedEventPayload(
                model_id=spec.id,
                revision=spec.revision,
                backend_id=spec.backend_id,
                resolved_device=resolved_dev_str,
                cache_hit=False,
            ).to_dict(),
        )
        _reply_v1(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            response_for="load",
            job_id=job_id,
            status="success",
            data=LoadResponseData(
                model_id=spec.id,
                revision=spec.revision,
                backend_id=spec.backend_id,
                resolved_device=resolved_dev_str,
                backend_runtime_version=runtime_ver,
                cache_hit=False,
            ).to_dict(),
        )
    except WorkerTaskError as exc:
        _reply_v1(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            response_for="load",
            job_id=job_id,
            status="error",
            error=ErrorDetail(code=exc.code, message=exc.message, recoverable=exc.recoverable),
        )
    except ContractValidationError as exc:
        _reply_v1(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            response_for="load",
            job_id=job_id,
            status="error",
            error=ErrorDetail(code=exc.code, message=exc.message, recoverable=False),
        )
    except Exception as exc:
        logging.getLogger("worker").error("%s", traceback.format_exc())
        _reply_v1(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            response_for="load",
            job_id=job_id,
            status="error",
            error=ErrorDetail(code="MODEL_LOAD_FAILED", message=str(exc), recoverable=True),
        )
    finally:
        progress_stream.set_context(None, None)


def _read_and_verify_input(snapshot: JobRequestSnapshot) -> bytes:
    """Reads input_file ONCE in memory and verifies byte count & SHA-256 against snapshot."""
    input_path = Path(snapshot.input_file)
    try:
        raw_bytes = input_path.read_bytes()
    except FileNotFoundError as exc:
        raise WorkerTaskError("INPUT_FILE_MISSING", f"Input file not found: {input_path}", recoverable=False) from exc
    except OSError as exc:
        raise WorkerTaskError("INPUT_READ_ERROR", f"Failed to read input file {input_path}: {exc}", recoverable=False) from exc

    actual_fp = InputFingerprint(
        size_bytes=len(raw_bytes),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )
    if actual_fp != snapshot.input_fingerprint:
        raise WorkerTaskError(
            "INPUT_FILE_MODIFIED",
            f"Input file {input_path} changed since snapshot creation",
            recoverable=False,
        )
    return raw_bytes


def _handle_infer(
    req: dict[str, object],
    real_stdout: Any,
    session: SessionState,
    progress_stream: ProgressStream,
) -> None:
    req_id = cast(str, req["req_id"])
    job_id = cast(str | None, req.get("job_id"))
    progress_stream.set_context(req_id, job_id)
    input_file_str = ""
    staging_dir: Path | None = None
    staging_lock: ExclusiveFileLock | None = None

    try:
        snapshot = JobRequestSnapshot.from_dict(req.get("snapshot"))
        input_file_str = snapshot.input_file
        job_id = snapshot.job_id

        if not session.is_loaded or session.session_key is None:
            raise WorkerTaskError("NO_MODEL_LOADED", "No model loaded for inference", recoverable=True)
        if session.session_key.model_id != snapshot.model_spec_snapshot.id or session.session_key.spec_digest != snapshot.spec_digest:
            raise WorkerTaskError("SESSION_MISMATCH", "Loaded session does not match job snapshot", recoverable=True)

        import numpy as np
        import soundfile as sf
        import torch
        from bs_roformer.utils import demix_track

        _emit_event(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            job_id=job_id,
            event=WorkerEventType.INFER_START.value,
            payload=InferStartEventPayload(
                input_file=snapshot.input_file,
                model_id=snapshot.model_spec_snapshot.id,
            ).to_dict(),
        )
        _emit_event(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            job_id=job_id,
            event="stage",
            payload=StageEventPayload(stage="preparing", detail=f"Verifying {Path(snapshot.input_file).name}").to_dict(),
        )

        # Open & verify input bytes ONCE to prevent TOCTOU tampering between snapshot and inference.
        raw_bytes = _read_and_verify_input(snapshot)

        raw_chunk_preset = str(snapshot.model_options.get("chunk_preset", "auto"))
        overlap = int(cast(int, snapshot.model_options.get("roformer_overlap", 4)))
        chunk_size, resolved_preset = _resolve_chunk_size_and_preset(session.config, raw_chunk_preset, session.vram_limit)
        hop = _get_hop_length(session.config)

        if hasattr(session.config, "inference"):
            session.config.inference.chunk_size = chunk_size
            session.config.inference.num_overlap = overlap
            if hasattr(session.config.inference, "dim_t") and hop:
                session.config.inference.dim_t = chunk_size // hop
        if hasattr(session.config, "audio"):
            session.config.audio.chunk_size = chunk_size
            if hasattr(session.config.audio, "dim_t") and hop:
                session.config.audio.dim_t = chunk_size // hop
            if hasattr(session.config.audio, "num_overlap"):
                session.config.audio.num_overlap = overlap

        resolved_precision = "fp16" if session.resolved_device.startswith("cuda") else "fp32"
        resolved_options: dict[str, int | float | bool | str | None] = {
            "chunk_preset": resolved_preset,
            "chunk_samples": int(chunk_size),
            "roformer_overlap": overlap,
        }
        compat_digest = compute_result_compat_digest(
            input_fingerprint=snapshot.input_fingerprint,
            model_id=snapshot.model_spec_snapshot.id,
            revision=snapshot.model_spec_snapshot.revision,
            spec_digest=snapshot.spec_digest,
            resolved_options=resolved_options,
            resolved_device=session.resolved_device,
            precision=resolved_precision,
            seed=None,
            derived_outputs_enabled=snapshot.derived_outputs_enabled,
            export_policy=snapshot.export_policy,
            backend_runtime_version=session.backend_runtime_version,
        )

        _emit_event(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            job_id=job_id,
            event=WorkerEventType.PROGRESS_TEXT.value,
            payload={"text": f"Loading audio {Path(snapshot.input_file).name} into memory..."},
        )

        try:
            mix, sr = sf.read(io.BytesIO(raw_bytes))
        except Exception as read_err:
            try:
                res_proc = sp.run(
                    ["ffmpeg", "-y", "-i", "pipe:0", "-f", "wav", "pipe:1"],
                    input=raw_bytes,
                    check=True,
                    stdout=sp.PIPE,
                    stderr=sp.DEVNULL,
                )
                mix, sr = sf.read(io.BytesIO(res_proc.stdout))
            except Exception:
                raise WorkerTaskError("UNSUPPORTED_INPUT", f"Failed to decode audio: {read_err}", recoverable=False) from read_err

        original_mono = mix.ndim == 1
        if original_mono:
            mix = np.stack([mix, mix], axis=-1)

        _emit_event(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            job_id=job_id,
            event="stage",
            payload=StageEventPayload(stage="separating", detail="Running model separation").to_dict(),
        )

        mixture = torch.tensor(mix.T, dtype=torch.float32)
        safe_model = SafeModelWrapper(session.model)
        res, _ = demix_track(session.config, safe_model, mixture, session.device, None)

        instruments: list[str] = list(session.config.training.instruments)
        target_instr = getattr(session.config.training, "target_instrument", None)
        if target_instr is not None:
            instruments = [str(target_instr)]

        base_dir = Path(snapshot.output_policy.base_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        target_dir = Path(snapshot.output_policy.target_dir)
        staging_dir = base_dir / f".staging-{snapshot.job_id}"
        staging_lock_path = base_dir / f".staging-{snapshot.job_id}.lock"
        publish_lock_path = base_dir / ".publish.lock"

        staging_lock = ExclusiveFileLock(staging_lock_path, timeout_sec=5.0, cleanup_on_exit=True)
        _ = staging_lock.__enter__()
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)

        _emit_event(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            job_id=job_id,
            event="stage",
            payload=StageEventPayload(stage="exporting", detail="Exporting separated stems").to_dict(),
        )

        export_format = snapshot.export_policy.format.value
        safe_stem = snapshot.output_policy.safe_track_stem
        exported_files: list[ExportedFileInfo] = []

        def save_track(data: Any, stem_name: str, kind: str) -> None:
            assert staging_dir is not None
            arr = np.asarray(data, dtype=np.float32)
            base_name = f"{safe_stem}_{stem_name}"
            channels = 1 if arr.ndim == 1 else int(arr.shape[1])
            duration_samples = int(arr.shape[0])
            peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0

            if export_format == AudioExportFormat.MP3_320.value:
                filename = f"{base_name}.mp3"
                stage_path = staging_dir / filename
                temp_wav = staging_dir / f"{base_name}.temp.wav"
                sf.write(temp_wav, arr, sr, subtype="FLOAT")
                try:
                    _ = sp.run(
                        ["ffmpeg", "-y", "-i", str(temp_wav), "-b:a", "320k", str(stage_path)],
                        check=True,
                        stdout=sp.DEVNULL,
                        stderr=sp.DEVNULL,
                    )
                except FileNotFoundError as exc:
                    raise WorkerTaskError(
                        "FFMPEG_MISSING",
                        "FFmpeg is required for MP3 export. Please install FFmpeg or choose WAV/FLAC format.",
                        recoverable=False,
                    ) from exc
                finally:
                    temp_wav.unlink(missing_ok=True)
            elif export_format == AudioExportFormat.FLAC.value:
                filename = f"{base_name}.flac"
                stage_path = staging_dir / filename
                sf.write(stage_path, arr, sr, format="FLAC")
            elif export_format == AudioExportFormat.WAV_16.value:
                filename = f"{base_name}.wav"
                stage_path = staging_dir / filename
                sf.write(stage_path, arr, sr, subtype="PCM_16")
            elif export_format == AudioExportFormat.WAV_24.value:
                filename = f"{base_name}.wav"
                stage_path = staging_dir / filename
                sf.write(stage_path, arr, sr, subtype="PCM_24")
            else:
                filename = f"{base_name}.wav"
                stage_path = staging_dir / filename
                sf.write(stage_path, arr, sr, subtype="FLOAT")

            exported_files.append(
                ExportedFileInfo(
                    stem=stem_name,
                    kind="derived" if kind == "derived" else "stem",
                    path=str(target_dir / filename),
                    format=export_format,
                    sample_rate=int(sr),
                    channels=channels,
                    duration_samples=duration_samples,
                    peak=peak,
                    size_bytes=int(stage_path.stat().st_size),
                )
            )

        for instr in instruments:
            track_output = res[instr].T
            if original_mono:
                track_output = track_output[:, 0]
            save_track(track_output, instr, "stem")

        if instruments and "instrumental" in snapshot.derived_outputs_enabled:
            instrumental = mix - res[instruments[0]].T
            if original_mono:
                instrumental = instrumental[:, 0]
            save_track(instrumental, "instrumental", "derived")

        manifest = PublishManifest(
            schema_version=SCHEMA_VERSION,
            job_id=snapshot.job_id,
            committed_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            request_digest=snapshot.request_digest,
            result_compat_digest=compat_digest,
            spec_digest=snapshot.spec_digest,
            model_id=snapshot.model_spec_snapshot.id,
            revision=snapshot.model_spec_snapshot.revision,
            resolved_device=session.resolved_device,
            resolved_options=resolved_options,
            input_fingerprint=snapshot.input_fingerprint,
            source_sample_rate=int(sr),
            processing_sample_rate=int(sr),
            export_sample_rate=int(sr),
            attenuation_factor=1.0,
            created_files=tuple(exported_files),
            warnings=(),
        )

        manifest_stage_path = staging_dir / "manifest.json"
        with open(manifest_stage_path, "w", encoding="utf-8") as mf:
            _ = mf.write(json.dumps(manifest.to_dict(), indent=2, allow_nan=False))
            mf.flush()
            os.fsync(mf.fileno())

        # Atomic Commit Point under .publish.lock
        with ExclusiveFileLock(publish_lock_path, timeout_sec=15.0):
            if target_dir.exists():
                raise WorkerTaskError(
                    "PUBLISH_CONFLICT",
                    f"Target output directory already exists: {target_dir}",
                    recoverable=False,
                )
            os.replace(staging_dir, target_dir)
            staging_dir = None

        job_result = JobResult(
            job_id=snapshot.job_id,
            status="Finished",
            output_dir=str(target_dir),
            manifest_path=str(target_dir / "manifest.json"),
            resolved_device=session.resolved_device,
            resolved_options=resolved_options,
            source_sample_rate=int(sr),
            processing_sample_rate=int(sr),
            export_sample_rate=int(sr),
            attenuation_factor=1.0,
            skipped_existing=False,
            reused_from_job_id=None,
            created_files=manifest.created_files,
            existing_files=(),
            warnings=(),
        )

        _emit_event(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            job_id=job_id,
            event=WorkerEventType.INFER_DONE.value,
            payload=InferDoneEventPayload(input_file=snapshot.input_file, status="success").to_dict(),
        )
        _reply_v1(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            response_for="infer",
            job_id=job_id,
            status="success",
            data=job_result.to_dict(),
        )
    except WorkerTaskError as exc:
        if input_file_str and job_id:
            with contextlib.suppress(Exception):
                _emit_event(
                    real_stdout,
                    generation_id=session.generation_id,
                    req_id=req_id,
                    job_id=job_id,
                    event=WorkerEventType.INFER_DONE.value,
                    payload=InferDoneEventPayload(input_file=input_file_str, status="error").to_dict(),
                )
        _reply_v1(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            response_for="infer",
            job_id=job_id,
            status="error",
            error=ErrorDetail(code=exc.code, message=exc.message, recoverable=exc.recoverable),
        )
    except ContractValidationError as exc:
        _reply_v1(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            response_for="infer",
            job_id=job_id,
            status="error",
            error=ErrorDetail(code=exc.code, message=exc.message, recoverable=False),
        )
    except Exception as exc:
        logging.getLogger("worker").error("%s", traceback.format_exc())
        if input_file_str and job_id:
            with contextlib.suppress(Exception):
                _emit_event(
                    real_stdout,
                    generation_id=session.generation_id,
                    req_id=req_id,
                    job_id=job_id,
                    event=WorkerEventType.INFER_DONE.value,
                    payload=InferDoneEventPayload(input_file=input_file_str, status="error").to_dict(),
                )
        _reply_v1(
            real_stdout,
            generation_id=session.generation_id,
            req_id=req_id,
            response_for="infer",
            job_id=job_id,
            status="error",
            error=ErrorDetail(code="INFER_FAILED", message=str(exc), recoverable=True),
        )
    finally:
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if staging_lock is not None:
            staging_lock.release()
        progress_stream.set_context(None, None)


# ---------------------------------------------------------------------------
# Top-level entry points
# ---------------------------------------------------------------------------


def handle_registry() -> None:
    import bs_roformer
    from bs_roformer.download import default_models_dir

    registry_list: list[dict[str, Any]] = []
    mdir = default_models_dir()
    for category in bs_roformer.MODEL_REGISTRY.categories():
        for model in bs_roformer.MODEL_REGISTRY.list(category):
            ckpt_path = mdir / model.slug / model.checkpoint
            registry_list.append(
                {
                    "id": model.slug,
                    "name": model.name,
                    "category": category,
                    "stems": model.default_sources,
                    "checkpoint": model.checkpoint,
                    "installed": ckpt_path.exists(),
                }
            )

    _ = sys.stdout.write(json.dumps({"status": "success", "data": registry_list}) + "\n")
    _ = sys.stdout.flush()
    sys.exit(0)


def handle_serve(generation_id: int) -> None:
    # Capture real stdout before redirecting library prints to stderr/ProgressStream.
    real_stdout = sys.stdout
    original_stderr = sys.stderr

    progress_stream = ProgressStream(original_stderr, real_stdout, generation_id)
    sys.stdout = progress_stream  # type: ignore[assignment]
    sys.stderr = progress_stream  # type: ignore[assignment]

    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    logger = logging.getLogger("worker")

    session = SessionState(generation_id=generation_id)
    available_backends, unavailable_backends = _probe_backends()

    # Emit mandatory READY handshake immediately after starting serve mode.
    _emit_event(
        real_stdout,
        generation_id=generation_id,
        req_id=None,
        job_id=None,
        event="ready",
        payload=ReadyEventPayload(
            available_backends=available_backends,
            unavailable_backends=unavailable_backends,
        ).to_dict(),
    )

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue

        try:
            raw: object = json.loads(stripped)
            req = validate_ipc_envelope(raw)
        except (json.JSONDecodeError, ContractValidationError) as exc:
            logger.warning("Invalid IPC command ignored: %s", exc)
            continue

        if "command" not in req:
            continue

        cmd = cast(str, req["command"])
        req_id = cast(str, req["req_id"])
        job_id = cast(str | None, req.get("job_id"))
        msg_gen = cast(int, req["generation_id"])
        if msg_gen != generation_id:
            _reply_v1(
                real_stdout,
                generation_id=generation_id,
                req_id=req_id,
                response_for=cmd,
                job_id=job_id,
                status="error",
                error=ErrorDetail(
                    code="GENERATION_MISMATCH",
                    message=f"Expected generation_id={generation_id}, got {msg_gen}",
                    recoverable=False,
                ),
            )
            continue

        if cmd == WorkerCommand.LOAD:
            _handle_load(req, real_stdout, session, progress_stream)
        elif cmd == WorkerCommand.INFER:
            _handle_infer(req, real_stdout, session, progress_stream)
        elif cmd == WorkerCommand.CANCEL:
            _reply_v1(
                real_stdout,
                generation_id=generation_id,
                req_id=req_id,
                response_for="cancel",
                job_id=job_id,
                status="success",
                data=None,
            )
        elif cmd == WorkerCommand.EXIT:
            _reply_v1(
                real_stdout,
                generation_id=generation_id,
                req_id=req_id,
                response_for="exit",
                job_id=None,
                status="success",
                data=None,
            )
            sys.exit(0)


def main() -> None:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("--registry", action="store_true", help="Print registry as JSON and exit")
    _ = parser.add_argument("--serve", action="store_true", help="Start IPC v1 JSON server over stdio")
    _ = parser.add_argument("--generation", type=int, default=0, help="Worker generation identifier")

    args = parser.parse_args()

    if args.registry:
        handle_registry()
    elif args.serve:
        handle_serve(int(args.generation))
    else:
        _ = sys.stdout.write(json.dumps({"error": "No action specified"}) + "\n")
        _ = sys.stdout.flush()
        sys.exit(1)


if __name__ == "__main__":
    main()
