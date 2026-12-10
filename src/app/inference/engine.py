from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast, final

from app.core.logging import get_logger
from app.core.paths import get_python_exe, get_src_dir, get_worker_script_path
from app.core.validation import ContractValidationError
from app.inference.contracts import (
    PROTOCOL_VERSION,
    ErrorDetail,
    JobRequestSnapshot,
    LoadCommandPayload,
    ReadyEventPayload,
    validate_ipc_envelope,
)
from app.inference.process_control import ChildProcessHandle, spawn_contained_child
from app.inference.protocol import WorkerCommand

logger = get_logger(__name__)

_DEFAULT_STARTUP_TIMEOUT_SEC = 15.0
_GRACEFUL_EXIT_TIMEOUT_SEC = 0.25
_PROCESS_WAIT_TIMEOUT_SEC = 3.0


@dataclass(frozen=True, slots=True)
class WorkerResponse:
    req_id: str
    generation_id: int
    response_for: str
    status: str
    job_id: str | None = None
    data: Any = None
    error: ErrorDetail | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True)
class WorkerEvent:
    event: str
    generation_id: int
    req_id: str | None = None
    job_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    ready_payload: ReadyEventPayload | None = None


@dataclass(slots=True)
class _PendingRequest:
    req_id: str
    command: str
    generation_id: int
    job_id: str | None
    callback: Callable[[WorkerResponse], None]


@final
class WorkerClient:
    """IPC v1 client with sole generation_id ownership and Windows Job Object containment."""

    def __init__(
        self,
        on_event: Callable[[WorkerEvent], None],
        *,
        python_exe: Path | None = None,
        worker_script: Path | None = None,
        src_dir: Path | None = None,
        startup_timeout_sec: float = _DEFAULT_STARTUP_TIMEOUT_SEC,
    ) -> None:
        self.on_event: Callable[[WorkerEvent], None] = on_event
        self.python_exe: Path = python_exe if python_exe is not None else get_python_exe()
        self.worker_script: Path = worker_script if worker_script is not None else get_worker_script_path()
        self.src_dir: Path = src_dir if src_dir is not None else get_src_dir()
        self.startup_timeout_sec: float = max(0.1, float(startup_timeout_sec))

        self._lock: threading.Lock = threading.Lock()
        self._start_lock: threading.Lock = threading.Lock()
        self._generation_id: int = 0
        self._active_gen_id: int = 0
        self._process: ChildProcessHandle | None = None
        self._running: bool = False
        self._pending_requests: dict[str, _PendingRequest] = {}

        self._ready_event: threading.Event | None = None
        self._ready_payload: ReadyEventPayload | None = None

        self._reaping_proc: ChildProcessHandle | None = None
        self._reap_owner_tid: int | None = None
        self._reap_done_event: threading.Event | None = None

    @property
    def generation_id(self) -> int:
        with self._lock:
            return self._generation_id

    @property
    def ready_payload(self) -> ReadyEventPayload | None:
        with self._lock:
            return self._ready_payload

    @property
    def is_alive(self) -> bool:
        with self._lock:
            proc = self._process
            running = self._running
        return running and proc is not None and proc.poll() is None

    def start(self) -> bool:
        """Stops any previous worker completely, increments generation_id, spawns suspended -> Job Object, waits for READY."""
        if not self.python_exe.exists():
            logger.error("Python runtime not found at %s. Cannot start worker.", self.python_exe)
            return False
        if getattr(sys, "frozen", False):
            with contextlib.suppress(OSError):
                if self.python_exe.resolve() == Path(sys.executable).resolve():
                    logger.error(
                        "Refusing to launch frozen GUI executable %s as worker Python runtime.",
                        self.python_exe,
                    )
                    return False
        if not self.worker_script.exists():
            logger.error("Worker script not found at %s. Cannot start worker.", self.worker_script)
            return False

        with self._start_lock:
            return self._start_serialized()

    def _start_serialized(self) -> bool:
        # Ensure previous process and its Job Object are completely dead before starting a new generation.
        self.stop()

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(self.src_dir)

        with self._lock:
            if self._process is not None or self._reaping_proc is not None:
                logger.error("Cannot start new worker while previous process cleanup is active.")
                return False

            self._generation_id += 1
            gen_id = self._generation_id
            ready_event = threading.Event()
            self._ready_event = ready_event
            self._ready_payload = None

            args = [
                str(self.python_exe),
                str(self.worker_script),
                "--serve",
                "--generation",
                str(gen_id),
            ]
            logger.info("Starting worker generation %d: %s", gen_id, self.worker_script)
            try:
                proc = spawn_contained_child(args, cwd=self.src_dir, env=env)
            except Exception as exc:
                logger.error("Failed to spawn worker generation %d: %s", gen_id, exc)
                return False

            self._process = proc
            self._active_gen_id = gen_id
            self._running = True

            stdout_thread = threading.Thread(
                target=self._read_stdout,
                args=(proc, gen_id),
                name=f"worker-stdout-g{gen_id}",
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=self._read_stderr,
                args=(proc, gen_id),
                name=f"worker-stderr-g{gen_id}",
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()

        # Wait for READY handshake OUTSIDE self._lock so stdout reader is never blocked.
        ready_arrived = ready_event.wait(timeout=self.startup_timeout_sec)

        with self._lock:
            ready_ok = (
                ready_arrived
                and self._process is proc
                and self._active_gen_id == gen_id
                and self._running
                and self._ready_payload is not None
                and proc.poll() is None
            )

        if not ready_ok:
            logger.error(
                "WORKER_START_FAILED: worker generation %d failed READY handshake (timed_out=%s)",
                gen_id,
                not ready_arrived,
            )
            self._reap_process(proc, gen_id, send_exit=False, unexpected=True)
            return False

        logger.info("Worker generation %d is READY", gen_id)
        return True

    def _read_stdout(self, proc: ChildProcessHandle, gen_id: int) -> None:
        stdout = proc.stdout
        while stdout is not None:
            try:
                line = stdout.readline()
            except Exception as exc:
                logger.debug("Worker stdout read ended (gen=%d): %s", gen_id, exc)
                break
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue

            try:
                raw: object = json.loads(stripped)
            except json.JSONDecodeError as exc:
                logger.warning("Non-JSON stdout from worker (gen=%d): %s (%s)", gen_id, stripped, exc)
                continue

            if not isinstance(raw, dict):
                logger.warning("Ignoring non-dict IPC line (gen=%d)", gen_id)
                continue

            raw_dict = cast(dict[str, object], raw)
            if "status" in raw_dict:
                self._handle_response_message(raw_dict, proc, gen_id)
            elif "event" in raw_dict:
                self._handle_event_message(raw_dict, proc, gen_id)
            else:
                logger.warning("Ignoring unrecognized IPC message from worker (gen=%d): %s", gen_id, raw_dict)

        self._reap_process(proc, gen_id, send_exit=False, unexpected=None)

    def _handle_event_message(
        self,
        raw_dict: dict[str, object],
        proc: ChildProcessHandle,
        gen_id: int,
    ) -> None:
        try:
            env = validate_ipc_envelope(raw_dict)
        except ContractValidationError as exc:
            logger.warning("Invalid IPC event from worker (gen=%d): %s", gen_id, exc)
            return

        msg_gen_id = cast(int, env["generation_id"])
        if msg_gen_id != gen_id:
            logger.warning("Ignoring IPC event with mismatched generation_id=%d (expected %d)", msg_gen_id, gen_id)
            return

        event_name = cast(str, env["event"])
        req_id = cast(str | None, env.get("req_id"))
        job_id = cast(str | None, env.get("job_id"))
        raw_payload = env.get("payload")
        payload = dict(cast(Mapping[str, Any], raw_payload)) if isinstance(raw_payload, Mapping) else {}
        ready_obj: ReadyEventPayload | None = None

        if event_name == "ready":
            ready_obj = ReadyEventPayload.from_dict(payload)
            with self._lock:
                if self._process is proc and self._active_gen_id == gen_id:
                    self._ready_payload = ready_obj
                    if self._ready_event is not None:
                        self._ready_event.set()
        else:
            with self._lock:
                if self._process is not proc or self._active_gen_id != gen_id or not self._running:
                    return

        try:
            self.on_event(
                WorkerEvent(
                    event=event_name,
                    generation_id=gen_id,
                    req_id=req_id,
                    job_id=job_id,
                    payload=payload,
                    ready_payload=ready_obj,
                )
            )
        except Exception as exc:
            logger.error("Unhandled exception in WorkerClient.on_event(%s): %s", event_name, exc)

    def _handle_response_message(
        self,
        raw_dict: dict[str, object],
        proc: ChildProcessHandle,
        gen_id: int,
    ) -> None:
        req_id_raw = raw_dict.get("req_id")
        if not isinstance(req_id_raw, str) or not req_id_raw:
            logger.warning("Ignoring IPC response missing valid req_id (gen=%d)", gen_id)
            return

        msg_gen_raw = raw_dict.get("generation_id")
        if msg_gen_raw != gen_id:
            logger.warning(
                "Ignoring IPC response with mismatched generation_id=%r (expected %d)",
                msg_gen_raw,
                gen_id,
            )
            return

        with self._lock:
            pending = self._pending_requests.pop(req_id_raw, None)

        if pending is None:
            logger.debug("No pending callback for req_id=%s (gen=%d)", req_id_raw, gen_id)
            return

        try:
            env = validate_ipc_envelope(raw_dict, expected_command=pending.command)
        except ContractValidationError as exc:
            logger.error("Invalid IPC response for %s (req_id=%s): %s", pending.command, req_id_raw, exc)
            err_detail = ErrorDetail(code="INVALID_IPC_RESPONSE", message=str(exc), recoverable=False)
            resp = WorkerResponse(
                req_id=req_id_raw,
                generation_id=pending.generation_id,
                response_for=pending.command,
                status="error",
                job_id=pending.job_id,
                data=None,
                error=err_detail,
                error_message=str(exc),
            )
        else:
            status = cast(str, env["status"])
            resp_job_id = cast(str | None, env.get("job_id"))
            err_raw = env.get("error")
            err_detail = ErrorDetail.from_dict(err_raw) if err_raw is not None else None
            err_msg = err_detail.message if err_detail is not None else None

            if resp_job_id != pending.job_id:
                mismatch_msg = (
                    f"Response job_id ({resp_job_id!r}) does not match expected pending job_id ({pending.job_id!r})"
                )
                logger.error("IPC job_id mismatch for %s (req_id=%s): %s", pending.command, req_id_raw, mismatch_msg)
                resp = WorkerResponse(
                    req_id=req_id_raw,
                    generation_id=pending.generation_id,
                    response_for=cast(str, env.get("response_for", pending.command)),
                    status="error",
                    job_id=pending.job_id,
                    data=None,
                    error=ErrorDetail(code="JOB_ID_MISMATCH", message=mismatch_msg, recoverable=False),
                    error_message=mismatch_msg,
                )
            else:
                resp = WorkerResponse(
                    req_id=req_id_raw,
                    generation_id=pending.generation_id,
                    response_for=cast(str, env.get("response_for", pending.command)),
                    status=status,
                    job_id=resp_job_id if resp_job_id is not None else pending.job_id,
                    data=env.get("data"),
                    error=err_detail,
                    error_message=err_msg,
                )

        try:
            pending.callback(resp)
        except Exception as exc:
            logger.error("Unhandled exception in response callback for req_id=%s: %s", req_id_raw, exc)

    def _read_stderr(self, proc: ChildProcessHandle, gen_id: int) -> None:
        stderr = proc.stderr
        while stderr is not None:
            try:
                line = stderr.readline()
            except Exception:
                break
            if not line:
                break
            stripped = line.strip()
            if stripped:
                logger.info("[worker g%d stderr] %s", gen_id, stripped)

    def send_command(
        self,
        command: WorkerCommand | str,
        *,
        job_id: str | None = None,
        payload: LoadCommandPayload | Mapping[str, object] | None = None,
        snapshot: JobRequestSnapshot | Mapping[str, object] | None = None,
        callback: Callable[[WorkerResponse], None] | None = None,
    ) -> str | None:
        """Sends a validated IPC v1 command envelope for the current worker generation."""
        cmd_str = command.value if isinstance(command, WorkerCommand) else str(command)
        req_id = str(uuid.uuid4())

        with self._lock:
            proc = self._process
            running = self._running
            gen_id = self._active_gen_id
            if not running or proc is None or proc.poll() is not None or proc.stdin is None:
                proc = None

        if proc is None:
            logger.error("Cannot send command %s: worker is not running", cmd_str)
            if callback is not None:
                callback(
                    WorkerResponse(
                        req_id=req_id,
                        generation_id=gen_id,
                        response_for=cmd_str,
                        status="worker_stopped",
                        job_id=job_id,
                        error=ErrorDetail(code="WORKER_NOT_RUNNING", message="Worker process is not running", recoverable=True),
                        error_message="Worker process is not running",
                    )
                )
            return None

        envelope: dict[str, object] = {
            "protocol_version": PROTOCOL_VERSION,
            "req_id": req_id,
            "generation_id": gen_id,
            "command": cmd_str,
            "job_id": job_id,
        }
        if snapshot is not None:
            envelope["snapshot"] = snapshot.to_dict() if isinstance(snapshot, JobRequestSnapshot) else dict(snapshot)
        if payload is not None:
            envelope["payload"] = payload.to_dict() if isinstance(payload, LoadCommandPayload) else dict(payload)

        _ = validate_ipc_envelope(envelope)

        if callback is not None:
            with self._lock:
                # Re-check under lock that worker did not stop concurrently while validating
                if self._process is not proc or not self._running:
                    proc = None
                else:
                    self._pending_requests[req_id] = _PendingRequest(
                        req_id=req_id,
                        command=cmd_str,
                        generation_id=gen_id,
                        job_id=job_id,
                        callback=callback,
                    )

        if proc is None:
            if callback is not None:
                callback(
                    WorkerResponse(
                        req_id=req_id,
                        generation_id=gen_id,
                        response_for=cmd_str,
                        status="worker_stopped",
                        job_id=job_id,
                        error=ErrorDetail(code="WORKER_NOT_RUNNING", message="Worker stopped before command dispatch", recoverable=True),
                        error_message="Worker stopped before command dispatch",
                    )
                )
            return None

        try:
            assert proc.stdin is not None
            _ = proc.stdin.write(json.dumps(envelope, allow_nan=False) + "\n")
            proc.stdin.flush()
            return req_id
        except Exception as exc:
            logger.error("Failed to send IPC command %s (req_id=%s): %s", cmd_str, req_id, exc)
            popped: _PendingRequest | None = None
            with self._lock:
                popped = self._pending_requests.pop(req_id, None)
            if popped is not None:
                popped.callback(
                    WorkerResponse(
                        req_id=req_id,
                        generation_id=gen_id,
                        response_for=cmd_str,
                        status="worker_stopped",
                        job_id=job_id,
                        error=ErrorDetail(code="IPC_WRITE_FAILED", message=str(exc), recoverable=True),
                        error_message=str(exc),
                    )
                )
            elif callback is not None and self._running:
                callback(
                    WorkerResponse(
                        req_id=req_id,
                        generation_id=gen_id,
                        response_for=cmd_str,
                        status="error",
                        job_id=job_id,
                        error=ErrorDetail(code="IPC_WRITE_FAILED", message=str(exc), recoverable=True),
                        error_message=str(exc),
                    )
                )
            return None

    def stop(self, *, force: bool = False) -> None:
        """Stops the active worker, kills its Job Object tree, waits for process exit, and drains callbacks."""
        wait_event: threading.Event | None = None
        owner_tid: int | None = None
        proc: ChildProcessHandle | None = None
        gen_id = 0

        with self._lock:
            if self._process is not None:
                proc = self._process
                gen_id = self._active_gen_id
            elif self._reaping_proc is not None:
                wait_event = self._reap_done_event
                owner_tid = self._reap_owner_tid

        if proc is not None:
            self._reap_process(proc, gen_id, send_exit=not force, unexpected=False)
        elif wait_event is not None and owner_tid != threading.get_ident():
            _ = wait_event.wait(timeout=_PROCESS_WAIT_TIMEOUT_SEC + 1.0)

    def _reap_process(
        self,
        proc: ChildProcessHandle,
        gen_id: int,
        *,
        send_exit: bool,
        unexpected: bool | None,
    ) -> None:
        done_event: threading.Event | None = None
        owner_tid: int | None = None
        pending: list[_PendingRequest] = []
        was_unexpected = False

        with self._lock:
            if self._reaping_proc is proc:
                done_event = self._reap_done_event
                owner_tid = self._reap_owner_tid
                is_owner = False
            elif self._process is not proc or self._active_gen_id != gen_id:
                return
            else:
                was_unexpected = self._running if unexpected is None else unexpected
                self._running = False
                self._reaping_proc = proc
                self._reap_owner_tid = threading.get_ident()
                self._reap_done_event = threading.Event()
                pending = list(self._pending_requests.values())
                self._pending_requests.clear()
                if self._ready_event is not None:
                    self._ready_event.set()
                is_owner = True

        if not is_owner:
            if done_event is not None and owner_tid != threading.get_ident():
                _ = done_event.wait(timeout=_PROCESS_WAIT_TIMEOUT_SEC + 1.0)
            return

        exit_code: int | None = None
        try:
            if send_exit and proc.poll() is None and proc.stdin is not None:
                with contextlib.suppress(Exception):
                    exit_env = {
                        "protocol_version": PROTOCOL_VERSION,
                        "req_id": f"exit-{uuid.uuid4()}",
                        "generation_id": gen_id,
                        "command": WorkerCommand.EXIT.value,
                        "job_id": None,
                    }
                    _ = proc.stdin.write(json.dumps(exit_env) + "\n")
                    proc.stdin.flush()
                with contextlib.suppress(Exception):
                    exit_code = proc.wait(timeout=_GRACEFUL_EXIT_TIMEOUT_SEC)

            if proc.poll() is None:
                proc.kill_tree()
                with contextlib.suppress(Exception):
                    exit_code = proc.wait(timeout=_PROCESS_WAIT_TIMEOUT_SEC)
            else:
                exit_code = proc.poll()

            proc.close()

            if was_unexpected:
                logger.error("Worker generation %d exited unexpectedly (exit_code=%s)", gen_id, exit_code)
        finally:
            # Release process ownership before firing callbacks so synchronous restarts from callbacks succeed cleanly.
            with self._lock:
                if self._process is proc:
                    self._process = None
                if self._reaping_proc is proc:
                    ev = self._reap_done_event
                    self._reaping_proc = None
                    self._reap_owner_tid = None
                    self._reap_done_event = None
                    if ev is not None:
                        ev.set()

        for req in pending:
            try:
                req.callback(
                    WorkerResponse(
                        req_id=req.req_id,
                        generation_id=req.generation_id,
                        response_for=req.command,
                        status="worker_stopped",
                        job_id=req.job_id,
                        data=None,
                        error=ErrorDetail(
                            code="WORKER_STOPPED",
                            message=f"Worker generation {gen_id} stopped (exit_code={exit_code})",
                            recoverable=True,
                        ),
                        error_message=f"Worker stopped (exit_code={exit_code})",
                    )
                )
            except Exception as exc:
                logger.error("Error invoking callback for req_id=%s during worker stop: %s", req.req_id, exc)

        try:
            self.on_event(
                WorkerEvent(
                    event="worker_stopped",
                    generation_id=gen_id,
                    req_id=None,
                    job_id=None,
                    payload={"exit_code": exit_code, "unexpected": was_unexpected},
                )
            )
        except Exception as exc:
            logger.error("Error invoking on_event(worker_stopped) for gen=%d: %s", gen_id, exc)
