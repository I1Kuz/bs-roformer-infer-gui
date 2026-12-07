from __future__ import annotations

import contextlib
import os
import sys
import time
from collections.abc import Generator
from pathlib import Path
from types import TracebackType
from typing import final

if sys.platform == "win32":
    import msvcrt


def try_acquire_exclusive_lock(lock_path: Path) -> int | None:
    """Attempts a non-blocking exclusive OS file lock; returns fd on success or None if held."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR
    fd: int | None = None
    try:
        fd = os.open(str(lock_path), flags, 0o666)
        if sys.platform == "win32":
            _ = os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except OSError:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        return None


def release_exclusive_lock(fd: int) -> None:
    """Unlocks and closes an exclusive lock descriptor."""
    try:
        if sys.platform == "win32":
            with contextlib.suppress(OSError):
                _ = os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)


@final
class ExclusiveFileLock:
    """Context manager for blocking or non-blocking OS-level file locks."""

    def __init__(self, lock_path: Path, *, timeout_sec: float = 30.0, cleanup_on_exit: bool = False) -> None:
        self.lock_path: Path = lock_path
        self.timeout_sec: float = max(0.0, float(timeout_sec))
        self.cleanup_on_exit: bool = cleanup_on_exit
        self._fd: int | None = None

    def acquire(self) -> bool:
        deadline = time.monotonic() + self.timeout_sec
        while True:
            fd = try_acquire_exclusive_lock(self.lock_path)
            if fd is not None:
                self._fd = fd
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)

    def release(self) -> None:
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            release_exclusive_lock(fd)
            if self.cleanup_on_exit:
                with contextlib.suppress(OSError):
                    self.lock_path.unlink(missing_ok=True)

    def __enter__(self) -> ExclusiveFileLock:
        if not self.acquire():
            raise TimeoutError(f"Timed out waiting for exclusive OS lock: {self.lock_path}")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()


@contextlib.contextmanager
def nonblocking_lock(lock_path: Path) -> Generator[bool, None, None]:
    """Tries once to acquire an exclusive OS lock; yields True if acquired, False otherwise."""
    fd = try_acquire_exclusive_lock(lock_path)
    if fd is None:
        yield False
        return
    try:
        yield True
    finally:
        release_exclusive_lock(fd)
