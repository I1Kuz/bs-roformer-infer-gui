"""Shared error and event callback types for toolkit-independent UI controllers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

Emit = Callable[[str, dict[str, Any]], None]


class ControllerError(Exception):
    """User-facing error: ``message`` is shown in the UI as is."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code: str = code
        self.message: str = message
