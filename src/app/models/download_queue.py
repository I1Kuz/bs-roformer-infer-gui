"""Sequential multi-model download queue for the Model Hub (reuses ModelManager.download_model)."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, Protocol, final

from app.core.logging import get_logger
from app.inference.adapters.base import ProgressCallback
from app.inference.artifacts import ArtifactError

logger = get_logger(__name__)

DownloadOutcome = Literal["ok", "cancelled", "error"]


class _Downloader(Protocol):
    def download_model(
        self,
        model_id: str,
        *,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> object: ...

    def ensure_disk_space_for(self, model_ids: Iterable[str]) -> None: ...


@dataclass(frozen=True, slots=True)
class DownloadEvent:
    kind: Literal["started", "progress", "done", "idle"]
    model_id: str = ""
    fraction: float = 0.0
    detail: str = ""
    outcome: DownloadOutcome | None = None
    error: str | None = None


@final
class DownloadQueue:
    """Runs downloads one at a time on a background thread; events are delivered via on_event (any thread)."""

    def __init__(self, downloader: _Downloader, on_event: Callable[[DownloadEvent], None]) -> None:
        self._downloader: _Downloader = downloader
        self._on_event: Callable[[DownloadEvent], None] = on_event
        self._cond: threading.Condition = threading.Condition()
        self._pending: deque[str] = deque()
        self._active: str | None = None
        self._active_cancel: threading.Event | None = None
        self._closed: bool = False
        self._thread: threading.Thread = threading.Thread(target=self._run, name="hub-download-queue", daemon=True)
        self._thread.start()

    @property
    def active(self) -> str | None:
        with self._cond:
            return self._active

    def pending(self) -> list[str]:
        with self._cond:
            return list(self._pending)

    def is_busy(self) -> bool:
        with self._cond:
            return self._active is not None or bool(self._pending)

    def contains(self, model_id: str) -> bool:
        with self._cond:
            return model_id == self._active or model_id in self._pending

    def enqueue(self, model_ids: Iterable[str]) -> list[str]:
        """Queues new ids (duplicates ignored). Raises ArtifactError(INSUFFICIENT_DISK_SPACE) for the whole batch."""
        with self._cond:
            if self._closed:
                return []
            queued = {*self._pending, *((self._active,) if self._active else ())}
            new_ids = [mid for mid in dict.fromkeys(model_ids) if mid not in queued]
            if not new_ids:
                return []
            # Disk space for everything not yet finished, checked before anything starts.
            self._downloader.ensure_disk_space_for([*self._pending, *new_ids])
            self._pending.extend(new_ids)
            self._cond.notify_all()
            return new_ids

    def cancel(self, model_id: str) -> bool:
        with self._cond:
            if model_id in self._pending:
                self._pending.remove(model_id)
                self._emit_locked(DownloadEvent("done", model_id, outcome="cancelled"))
                if self._active is None and not self._pending:
                    self._emit_locked(DownloadEvent("idle"))
                return True
            if model_id == self._active and self._active_cancel is not None:
                self._active_cancel.set()
                return True
            return False

    def cancel_all(self) -> None:
        with self._cond:
            dropped = list(self._pending)
            self._pending.clear()
            for mid in dropped:
                self._emit_locked(DownloadEvent("done", mid, outcome="cancelled"))
            if self._active_cancel is not None:
                self._active_cancel.set()
            elif dropped:
                self._emit_locked(DownloadEvent("idle"))

    def close(self, *, wait: bool = False, timeout: float = 5.0) -> None:
        self.cancel_all()
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if wait:
            self._thread.join(timeout)

    def _emit_locked(self, event: DownloadEvent) -> None:
        try:
            self._on_event(event)
        except Exception as exc:
            logger.warning("Download queue event handler failed: %s", exc)

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._closed:
                    _ = self._cond.wait()
                if self._closed and not self._pending:
                    return
                mid = self._pending.popleft()
                cancel = threading.Event()
                self._active = mid
                self._active_cancel = cancel
            self._emit_locked(DownloadEvent("started", mid))

            def _progress(_stage: str, frac: float, detail: str, _mid: str = mid) -> None:
                self._emit_locked(DownloadEvent("progress", _mid, fraction=frac, detail=detail))

            outcome: DownloadOutcome = "ok"
            err: str | None = None
            try:
                _ = self._downloader.download_model(mid, progress_cb=_progress, cancel_event=cancel)
            except ArtifactError as exc:
                if exc.code == "DOWNLOAD_CANCELLED":
                    outcome = "cancelled"
                else:
                    outcome, err = "error", f"[{exc.code}] {exc.message}"
            except Exception as exc:
                outcome, err = "error", str(exc)

            with self._cond:
                self._active = None
                self._active_cancel = None
                idle = not self._pending
            self._emit_locked(DownloadEvent("done", mid, outcome=outcome, error=err))
            if idle:
                self._emit_locked(DownloadEvent("idle"))
