# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownParameterType=false
# pyright: reportMissingImports=false, reportOptionalMemberAccess=false
#
# Rationale: torch and backend ML libraries are runtime-only dependencies
# installed in the portable Python runtime, not strictly stubbed in all envs.
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast, final

# Ensure src/ is in sys.path so 'app.*' imports work across all Python runtimes
_src_dir = Path(__file__).resolve().parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from app.core.validation import ContractValidationError
from app.inference.adapters import BackendAdapter, create_adapter
from app.inference.adapters.bs_roformer import AdapterError, resolve_bs_roformer_chunk_size
from app.inference.artifacts import ArtifactError, ArtifactStore
from app.inference.audio_pipeline import AudioPipeline, PipelineError
from app.inference.contracts import (
    PROTOCOL_VERSION,
    AdapterState,
    ErrorDetail,
    InferDoneEventPayload,
    InferStartEventPayload,
    JobRequestSnapshot,
    LoadCommandPayload,
    LoadResponseData,
    ModelLoadedEventPayload,
    ModelLoadingEventPayload,
    ProgressEventPayload,
    ReadyEventPayload,
    SessionKey,
    StageEventPayload,
    validate_ipc_envelope,
)
from app.inference.options import build_typed_options
from app.inference.protocol import WorkerCommand, WorkerEventType

# Ensure ffmpeg.exe (which sits next to python.exe) is in PATH
os.environ["PATH"] += os.pathsep + os.path.dirname(sys.executable)


def _resolve_chunk_size(config: Any, preset: str, vram_limit: float) -> int:  # pyright: ignore[reportUnusedFunction]
    """Compatibility alias used by existing chunk-preset unit tests."""
    return resolve_bs_roformer_chunk_size(config, preset, vram_limit)


@dataclass
class SessionState:
    """Holds all state for a single worker serve session."""

    generation_id: int = 0
    adapter: BackendAdapter | None = None
    session_key: SessionKey | None = None
    resolved_device: str = "cpu"
    backend_runtime_version: str = "0.0.0"
    artifact_store: ArtifactStore | None = None
    audio_pipeline: AudioPipeline = field(default_factory=AudioPipeline)

    @property
    def is_loaded(self) -> bool:
        return self.adapter is not None and self.session_key is not None

    def get_artifact_store(self) -> ArtifactStore:
        if self.artifact_store is None:
            self.artifact_store = ArtifactStore()
        return self.artifact_store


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


def _resolve_device_string(requested: str) -> str:
    if requested in ("auto", ""):
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        return "cuda:0"
    return requested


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
        resolved_dev_str = _resolve_device_string(payload.device_policy.requested_device.value)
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

        if session.adapter is not None:
            session.adapter.unload()
            session.adapter = None
            session.session_key = None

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

        def _on_progress(stage: str, prog: float, text: str) -> None:
            if job_id is None:
                return
            with contextlib.suppress(Exception):
                pl = ProgressEventPayload(stage=stage, progress=max(0.0, min(1.0, prog)), text=text)
                _emit_event(
                    real_stdout,
                    generation_id=session.generation_id,
                    req_id=req_id,
                    job_id=job_id,
                    event=WorkerEventType.PROGRESS.value,
                    payload=pl.to_dict(),
                )

        store = session.get_artifact_store()
        artifacts = store.resolve(
            spec,
            offline_mode=payload.artifact_policy.offline_mode,
            progress_cb=_on_progress,
        )

        adapter = create_adapter(spec.backend_id)
        merged_opts: dict[str, object] = {
            k: payload.load_options.get(k, fs.default)
            for k, fs in spec.parameter_schema.items()
        }
        typed_load_opts = build_typed_options(spec, merged_opts)
        adapter.validate(spec, typed_load_opts, artifacts)
        adapter.load(
            spec=spec,
            artifacts=artifacts,
            device=resolved_dev_str,
            vram_limit_gb=vram_limit,
            load_options=typed_load_opts,
            progress_cb=_on_progress,
            precision=str(payload.load_options.get("precision", "auto")),
        )

        runtime_ver = _get_backend_runtime_version(spec.backend_id)
        session.adapter = adapter
        session.resolved_device = resolved_dev_str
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
    except (ArtifactError, AdapterError) as exc:
        session.adapter = None
        session.session_key = None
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
        session.adapter = None
        session.session_key = None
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
        session.adapter = None
        session.session_key = None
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

    try:
        snapshot = JobRequestSnapshot.from_dict(req.get("snapshot"))
        input_file_str = snapshot.input_file
        job_id = snapshot.job_id

        if not session.is_loaded or session.adapter is None or session.session_key is None:
            raise AdapterError("NO_MODEL_LOADED", "No model loaded for inference", recoverable=True)
        if session.session_key.model_id != snapshot.model_spec_snapshot.id or session.session_key.spec_digest != snapshot.spec_digest:
            raise AdapterError("SESSION_MISMATCH", "Loaded session does not match job snapshot", recoverable=True)

        adapter = session.adapter
        typed_options = build_typed_options(snapshot.model_spec_snapshot, snapshot.model_options)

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

        if hasattr(adapter, "resolve_runtime_options"):
            resolved_options, precision = cast(Any, adapter).resolve_runtime_options(typed_options)
        else:
            resolved_options = dict(snapshot.model_options)
            precision = "fp16" if session.resolved_device.startswith("cuda") else "fp32"

        raw_seed = snapshot.model_options.get("seed")
        seed = int(raw_seed) if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else None

        def _on_progress(stage: str, prog: float, text: str) -> None:
            with contextlib.suppress(Exception):
                pl = ProgressEventPayload(stage=stage, progress=max(0.0, min(1.0, prog)), text=text)
                _emit_event(
                    real_stdout,
                    generation_id=session.generation_id,
                    req_id=req_id,
                    job_id=job_id,
                    event=WorkerEventType.PROGRESS.value,
                    payload=pl.to_dict(),
                )

        def _on_stage(stage: str, detail: str) -> None:
            with contextlib.suppress(Exception):
                _emit_event(
                    real_stdout,
                    generation_id=session.generation_id,
                    req_id=req_id,
                    job_id=job_id,
                    event="stage",
                    payload=StageEventPayload(stage=stage, detail=detail).to_dict(),
                )

        job_result = session.audio_pipeline.run(
            snapshot=snapshot,
            adapter=adapter,
            typed_options=typed_options,
            resolved_options=resolved_options,
            resolved_device=session.resolved_device,
            precision=precision,
            seed=seed,
            backend_runtime_version=session.backend_runtime_version,
            progress_cb=_on_progress,
            on_stage=_on_stage,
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
    except (PipelineError, AdapterError) as exc:
        if session.adapter is not None and getattr(session.adapter, "state", None) == AdapterState.POISONED:
            with contextlib.suppress(Exception):
                session.adapter.unload()
            session.adapter = None
            session.session_key = None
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
        if session.adapter is not None:
            with contextlib.suppress(Exception):
                session.adapter.unload()
            session.adapter = None
            session.session_key = None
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
    real_stdout = sys.stdout
    original_stderr = sys.stderr

    progress_stream = ProgressStream(original_stderr, real_stdout, generation_id)
    sys.stdout = progress_stream  # type: ignore[assignment]
    sys.stderr = progress_stream  # type: ignore[assignment]

    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    logger = logging.getLogger("worker")

    session = SessionState(generation_id=generation_id)
    available_backends, unavailable_backends = _probe_backends()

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
            if session.adapter is not None:
                with contextlib.suppress(Exception):
                    session.adapter.unload()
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
