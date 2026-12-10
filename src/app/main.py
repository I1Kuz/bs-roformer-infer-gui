import contextlib
import os
import sys
from pathlib import Path

# Ensure src/ is in the PYTHONPATH so imports like `from app.core...` work
current_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(current_dir))

from app.core.logging import setup_logging
from app.core.paths import ensure_directories, get_models_dir


def _enable_dpi_awareness() -> None:
    """Enables Per-Monitor V2 DPI awareness on Windows to prevent UI blurriness."""
    if sys.platform != "win32":
        return
    import ctypes

    with contextlib.suppress(Exception):
        # PROCESS_PER_MONITOR_DPI_AWARE_V2 = 2 (Windows 10 1703+)
        _ = ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    with contextlib.suppress(Exception):
        # Fallback for Windows 8.1 / older Windows 10
        _ = ctypes.windll.shcore.SetProcessDpiAwareness(1)
        return
    with contextlib.suppress(Exception):
        # Fallback for older Windows
        _ = ctypes.windll.user32.SetProcessDPIAware()


def _requested_ui(argv: list[str]) -> str:
    """``--ui=web`` (WebView2 PROPHECY interface) or ``--ui=tk`` (classic, default). Env: BSR_UI."""
    choice = os.environ.get("BSR_UI", "tk")
    for i, arg in enumerate(argv):
        if arg.startswith("--ui="):
            choice = arg.split("=", 1)[1]
        elif arg == "--ui" and i + 1 < len(argv):
            choice = argv[i + 1]
    return "web" if choice.strip().lower() == "web" else "tk"


def main() -> None:
    _enable_dpi_awareness()
    ensure_directories()
    # Force the library to use our appdata models directory
    os.environ["BS_ROFORMER_MODELS_PATH"] = str(get_models_dir())

    logger = setup_logging()

    if _requested_ui(sys.argv[1:]) == "web":
        from app.webui.app import run_web_ui, webview_available

        if webview_available():
            run_web_ui(debug="--debug" in sys.argv)
            return
        logger.warning("pywebview / WebView2 is unavailable; falling back to the classic interface")

    from app.gui.main_window import MainWindow

    app = MainWindow()
    app.mainloop()


if __name__ == "__main__":
    main()
