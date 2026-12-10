"""WebView2 (pywebview) entry point for the PROPHECY interface."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, cast

from app.core.i18n import get_translations
from app.core.logging import get_logger
from app.core.paths import get_resources_dir
from app.ui_core.controller import AppController
from app.webui.bridge import EventPump, WebApi, bind_window

logger = get_logger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def webview_available() -> bool:
    try:
        import webview  # noqa: F401  # pyright: ignore[reportUnusedImport]
    except Exception:
        return False
    return True


def _register_drop(window: Any, controller: AppController, pump: EventPump) -> None:
    """Native file drop: WebView2 hides real paths from JS, pywebview DOM events expose pywebviewFullPath."""
    from webview.dom import DOMEventHandler

    def _on_drop(event: dict[str, Any]) -> None:
        transfer = cast(dict[str, Any], event.get("dataTransfer") or {})
        files = cast(list[Any], transfer.get("files") or [])
        paths = [
            str(cast(dict[str, Any], f)["pywebviewFullPath"])
            for f in files
            if isinstance(f, dict) and cast(dict[str, Any], f).get("pywebviewFullPath")
        ]
        if not paths:
            return
        try:
            result = controller.add_paths(paths)
            pump.emit("dropped", result)
        except Exception as exc:
            pump.emit("error", {"message": getattr(exc, "message", str(exc))})

    def _noop(_event: dict[str, Any]) -> None:
        return None

    window.dom.document.events.dragover += DOMEventHandler(_noop, True, True)
    window.dom.document.events.drop += DOMEventHandler(_on_drop, True, True)


def run_web_ui(*, debug: bool = False) -> None:
    import importlib

    webview: Any = importlib.import_module("webview")

    pump_holder: dict[str, EventPump] = {}

    def _emit(kind: str, payload: dict[str, Any]) -> None:
        pump = pump_holder.get("pump")
        if pump is not None:
            pump.emit(kind, payload)

    controller = AppController(emit=_emit)
    pump = EventPump(controller)
    pump_holder["pump"] = pump
    api = WebApi(controller)

    window: Any = webview.create_window(
        get_translations().app_title,
        url=str(STATIC_DIR / "index.html"),
        js_api=api,
        width=1280,
        height=820,
        min_size=(1024, 680),
        background_color="#1a0508",
        text_select=False,
    )
    if window is None:
        raise RuntimeError("pywebview could not create the main window")
    bind_window(api, window)
    pump.attach(window)

    def _on_loaded() -> None:
        try:
            _register_drop(window, controller, pump)
        except Exception:
            logger.warning("File drop registration failed", exc_info=True)

    def _on_closed() -> None:
        pump.stop()
        controller.close()

    window.events.loaded += _on_loaded
    window.events.closed += _on_closed

    def _background() -> None:
        pump.start()
        threading.Thread(target=controller.boot, name="webui-boot", daemon=True).start()

    icon = get_resources_dir() / "icons" / "app.ico"
    webview.start(
        _background,
        debug=debug or bool(os.environ.get("BSR_WEBUI_DEBUG")),
        gui="edgechromium",
        icon=str(icon) if icon.exists() else None,
    )
