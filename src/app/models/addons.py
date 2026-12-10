"""Optional mastering add-ons installed into isolated virtual environments (thin-GUI safe).

Each add-on lives in ``%LOCALAPPDATA%\\BSRoFormer Studio\\addons\\<id>\\venv`` so GPL or heavy
dependencies never enter the GUI process or the main runtime. Installation is only ever started
by the user from the UI; nothing here downloads on import.

Execution: a DSP step that needs an add-on is run by :func:`run_addon_dsp_step` (called inside the
external runtime) which hands a temporary WAV to a stand-alone script under ``addon_scripts`` that
runs with the add-on's own interpreter.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, final

from app.core.logging import get_logger
from app.core.paths import get_app_data_dir, get_application_dir, get_python_exe

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from app.audio_lab.contracts import DspStepSpec

logger = get_logger(__name__)

_MARKER = "addon.json"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class AddonState(StrEnum):
    NOT_INSTALLED = "not_installed"
    INSTALLING = "installing"
    READY = "ready"
    ERROR = "error"


class AddonError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code: str = code


@final
@dataclass(frozen=True, slots=True)
class AddonSpec:
    id: str
    name: str
    description: str
    license: str
    packages: tuple[str, ...]
    python: str
    operations: tuple[str, ...]
    size_mb: int
    homepage: str
    needs_ffmpeg: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "license": self.license,
            "packages": list(self.packages),
            "python": self.python,
            "operations": list(self.operations),
            "size_mb": self.size_mb,
            "homepage": self.homepage,
            "needs_ffmpeg": self.needs_ffmpeg,
            "notes": self.notes,
            "copyleft": self.license.upper().startswith(("GPL", "AGPL")),
        }


ADDONS: tuple[AddonSpec, ...] = (
    AddonSpec(
        id="matchering",
        name="Matchering 2.0",
        description="Reference mastering: matches RMS, frequency response, peak amplitude and stereo width to a reference track.",
        license="GPL-3.0",
        packages=("matchering==2.0.6",),
        python="3.11",
        operations=("matchering_master",),
        size_mb=120,
        homepage="https://github.com/sergree/matchering",
    ),
    AddonSpec(
        id="pedalboard",
        name="Pedalboard (VST3 host)",
        description="Spotify's audio plugin host: run your own VST3 effects as a LAB chain step.",
        license="GPL-3.0",
        packages=("pedalboard>=0.9,<1.0",),
        python="3.11",
        operations=("vst3_fx",),
        size_mb=60,
        homepage="https://github.com/spotify/pedalboard",
        notes="Plugins run out-of-process; a crashing plugin cannot take the app down.",
    ),
    AddonSpec(
        id="audiosr",
        name="AudioSR (48 kHz upscaler)",
        description="Diffusion-based audio super-resolution: regenerates missing high frequencies of band-limited audio.",
        license="MIT",
        packages=("audiosr==0.0.7",),
        python="3.10",
        operations=("audiosr_upscale",),
        size_mb=6500,
        homepage="https://github.com/haoheliu/versatile_audio_super_resolution",
        needs_ffmpeg=True,
        notes="Downloads PyTorch and ~6 GB of model weights on first use; GPU strongly recommended.",
    ),
)

_BY_ID: dict[str, AddonSpec] = {a.id: a for a in ADDONS}
_SCRIPTS_DIR = Path(__file__).resolve().parent / "addon_scripts"


def get_addon_spec(addon_id: str) -> AddonSpec:
    spec = _BY_ID.get(addon_id)
    if spec is None:
        raise AddonError("UNKNOWN_ADDON", f"Unknown add-on: {addon_id!r}")
    return spec


def addons_root() -> Path:
    return get_app_data_dir() / "addons"


def addon_dir(addon_id: str, root: Path | None = None) -> Path:
    return (root if root is not None else addons_root()) / get_addon_spec(addon_id).id


def addon_python(addon_id: str, root: Path | None = None) -> Path:
    venv = addon_dir(addon_id, root) / "venv"
    return venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"


def is_addon_ready(addon_id: str, root: Path | None = None) -> bool:
    """True when the add-on venv exists and its install marker matches the registry's package pins."""
    try:
        spec = get_addon_spec(addon_id)
    except AddonError:
        return False
    marker = addon_dir(addon_id, root) / _MARKER
    if not addon_python(addon_id, root).is_file() or not marker.is_file():
        return False
    try:
        data = cast(object, json.loads(marker.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and cast(dict[str, object], data).get("packages") == list(spec.packages)


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def find_uv() -> Path | None:
    found = shutil.which("uv")
    if found:
        return Path(found)
    py = get_python_exe()
    for cand in (
        get_application_dir() / "uv.exe",
        get_app_data_dir() / "uv.exe",
        py.parent / "uv.exe",
        py.parent / "Scripts" / "uv.exe",
        py.parent / "uv",
    ):
        if cand.is_file():
            return cand
    return None


def install_commands(spec: AddonSpec, target: Path, *, uv: Path | None, base_python: Path) -> list[list[str]]:
    """Commands that create the venv and install the pinned packages (uv when available, else venv+pip)."""
    venv = target / "venv"
    py = venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"
    if uv is not None:
        return [
            [str(uv), "venv", "--python", spec.python, "--seed", str(venv)],
            [str(uv), "pip", "install", "--python", str(py), "soundfile", "numpy", *spec.packages],
        ]
    return [
        [str(base_python), "-m", "venv", str(venv)],
        [str(py), "-m", "pip", "install", "--disable-pip-version-check", "soundfile", "numpy", *spec.packages],
    ]


# A command runner streams output lines to ``on_line`` and returns the exit code; it must stop early
# (returning a non-zero code) once ``cancel`` is set.
CommandRunner = Callable[[list[str], Callable[[str], None], threading.Event], int]


def _default_command_runner(cmd: list[str], on_line: Callable[[str], None], cancel: threading.Event) -> int:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_NO_WINDOW,
    )
    out = proc.stdout
    assert out is not None

    def _watch() -> None:
        while proc.poll() is None:
            if cancel.is_set():
                with contextlib.suppress(Exception):
                    proc.kill()
                return
            time.sleep(0.1)

    threading.Thread(target=_watch, name="addon-install-watch", daemon=True).start()
    for line in out:
        on_line(line.rstrip())
    return proc.wait()


Emit = Callable[[str, dict[str, Any]], None]


@final
class AddonManager:
    """Tracks add-on states and runs one installation at a time in the background."""

    def __init__(
        self,
        *,
        root: Path | None = None,
        emit: Emit | None = None,
        runner: CommandRunner | None = None,
        uv_finder: Callable[[], Path | None] = find_uv,
        base_python: Callable[[], Path] = get_python_exe,
    ) -> None:
        self._root: Path = root if root is not None else addons_root()
        self._emit_fn: Emit | None = emit
        self._runner: CommandRunner = runner if runner is not None else _default_command_runner
        self._uv_finder: Callable[[], Path | None] = uv_finder
        self._base_python: Callable[[], Path] = base_python
        self._lock: threading.RLock = threading.RLock()
        self._installing: str | None = None
        self._cancel: threading.Event | None = None
        self._log: list[str] = []
        self._errors: dict[str, str] = {}
        self._thread: threading.Thread | None = None

    def set_emitter(self, emit: Emit | None) -> None:
        self._emit_fn = emit

    def _emit(self, payload: dict[str, Any]) -> None:
        fn = self._emit_fn
        if fn is not None:
            with contextlib.suppress(Exception):
                fn("addon", payload)

    def is_ready(self, addon_id: str) -> bool:
        return is_addon_ready(addon_id, self._root)

    def state_of(self, addon_id: str) -> AddonState:
        with self._lock:
            if self._installing == addon_id:
                return AddonState.INSTALLING
            if self.is_ready(addon_id):
                return AddonState.READY
            if addon_id in self._errors:
                return AddonState.ERROR
        return AddonState.NOT_INSTALLED

    def list_addons(self) -> dict[str, Any]:
        items: list[dict[str, object]] = []
        for spec in ADDONS:
            d = spec.to_dict()
            d["state"] = self.state_of(spec.id).value
            d["error"] = self._errors.get(spec.id, "")
            d["path"] = str(addon_dir(spec.id, self._root))
            items.append(d)
        with self._lock:
            log_tail = list(self._log[-12:])
            installing = self._installing
        return {
            "addons": items,
            "installing": installing,
            "log": log_tail,
            "ffmpeg": ffmpeg_available(),
            "uv": self._uv_finder() is not None,
        }

    def install(self, addon_id: str) -> dict[str, Any]:
        spec = get_addon_spec(addon_id)
        with self._lock:
            if self._installing is not None:
                raise AddonError("BUSY", f"Add-on {self._installing!r} is already being installed")
            if self.is_ready(spec.id):
                raise AddonError("ALREADY_INSTALLED", f"{spec.name} is already installed")
            self._installing = spec.id
            self._cancel = threading.Event()
            cancel = self._cancel
            self._log = []
            _ = self._errors.pop(spec.id, None)
        self._emit({"kind": "started", "addon_id": spec.id})
        thread = threading.Thread(target=self._install_worker, args=(spec, cancel), name=f"addon-install-{spec.id}", daemon=True)
        self._thread = thread
        thread.start()
        return self.list_addons()

    def _append_log(self, addon_id: str, line: str) -> None:
        if not line:
            return
        with self._lock:
            self._log.append(line[:300])
            if len(self._log) > 400:
                self._log = self._log[-200:]
        self._emit({"kind": "progress", "addon_id": addon_id, "line": line[:300]})

    def _install_worker(self, spec: AddonSpec, cancel: threading.Event) -> None:
        target = addon_dir(spec.id, self._root)
        error = ""
        try:
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            target.mkdir(parents=True, exist_ok=True)
            cmds = install_commands(spec, target, uv=self._uv_finder(), base_python=self._base_python())
            for cmd in cmds:
                if cancel.is_set():
                    raise AddonError("CANCELLED", "Installation cancelled")
                self._append_log(spec.id, "$ " + " ".join(Path(cmd[0]).name if i == 0 else part for i, part in enumerate(cmd)))
                code = self._runner(cmd, lambda line: self._append_log(spec.id, line), cancel)
                if cancel.is_set():
                    raise AddonError("CANCELLED", "Installation cancelled")
                if code != 0:
                    raise AddonError("INSTALL_FAILED", f"Command failed with exit code {code}")
            marker = {"id": spec.id, "packages": list(spec.packages), "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            _ = (target / _MARKER).write_text(json.dumps(marker, indent=2), encoding="utf-8")
        except Exception as exc:
            error = str(exc)
            code = getattr(exc, "code", "INSTALL_FAILED")
            if code == "CANCELLED":
                error = ""
            shutil.rmtree(target, ignore_errors=True)
            logger.warning("Add-on %s install failed: %s", spec.id, exc)
        with self._lock:
            self._installing = None
            self._cancel = None
            if error:
                self._errors[spec.id] = error
        self._emit({"kind": "done", "addon_id": spec.id, "ok": not error and self.is_ready(spec.id), "error": error})

    def cancel_install(self) -> dict[str, Any]:
        with self._lock:
            if self._cancel is not None:
                self._cancel.set()
        return self.list_addons()

    def uninstall(self, addon_id: str) -> dict[str, Any]:
        spec = get_addon_spec(addon_id)
        with self._lock:
            if self._installing == spec.id:
                raise AddonError("BUSY", "Cancel the running installation first")
            _ = self._errors.pop(spec.id, None)
        target = addon_dir(spec.id, self._root)
        if target.exists():
            shutil.rmtree(target)
        self._emit({"kind": "removed", "addon_id": spec.id})
        return self.list_addons()

    def wait(self, timeout: float = 10.0) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def close(self) -> None:
        _ = self.cancel_install()


# ---------------------------------------------------------------------------------------------
# Execution inside the external runtime
# ---------------------------------------------------------------------------------------------

_OP_TO_ADDON: dict[str, str] = {op: a.id for a in ADDONS for op in a.operations}


def run_addon_dsp_step(audio: NDArray[np.float32], sample_rate: int, step: DspStepSpec) -> NDArray[np.float32]:
    """Runs an add-on DSP step out-of-process with the add-on's interpreter; returns (N, 2) float32 at ``sample_rate``."""
    import numpy as np
    import soundfile as sf

    from app.audio_engine.mixer import resample_stereo

    addon_id = _OP_TO_ADDON.get(step.operation)
    if addon_id is None:
        raise AddonError("UNKNOWN_ADDON", f"No add-on provides {step.operation!r}")
    if not is_addon_ready(addon_id):
        raise AddonError("ADDON_NOT_INSTALLED", f"Add-on {addon_id!r} is not installed")
    script = _SCRIPTS_DIR / f"{step.operation}.py"
    if not script.is_file():
        raise AddonError("ADDON_SCRIPT_MISSING", f"Missing add-on script: {script.name}")

    with tempfile.TemporaryDirectory(prefix="bsr_addon_") as tmp:
        tmp_dir = Path(tmp)
        src = tmp_dir / "in.wav"
        dst = tmp_dir / "out.wav"
        sf.write(str(src), np.asarray(audio, dtype=np.float32), sample_rate, subtype="FLOAT")
        job = tmp_dir / "job.json"
        _ = job.write_text(
            json.dumps({"input": str(src), "output": str(dst), "sample_rate": sample_rate, "params": dict(step.params)}),
            encoding="utf-8",
        )
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [str(addon_python(addon_id)), "-I", str(script), str(job)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3 * 3600,
            env=env,
            creationflags=_NO_WINDOW,
            check=False,
        )
        if proc.returncode != 0 or not dst.is_file():
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
            raise AddonError("ADDON_FAILED", f"{step.operation} failed: {' | '.join(tail) or proc.returncode}")
        data, out_sr = sf.read(str(dst), dtype="float32", always_2d=True)
    arr = np.asarray(data, dtype=np.float32)
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    if int(out_sr) != sample_rate:
        arr = resample_stereo(arr, int(out_sr), sample_rate)
    # Keep the chain's timeline: AudioSR pads to its block size, plugins may add tail/latency.
    n_in = int(audio.shape[0])
    if arr.shape[0] > n_in:
        arr = arr[:n_in]
    elif arr.shape[0] < n_in:
        arr = np.concatenate([arr, np.zeros((n_in - arr.shape[0], 2), dtype=np.float32)], axis=0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def addon_states(root: Path | None = None) -> Mapping[str, bool]:
    return {a.id: is_addon_ready(a.id, root) for a in ADDONS}


if __name__ == "__main__":  # pragma: no cover - manual diagnostics
    print(json.dumps(dict(addon_states().items()), indent=2))
    sys.exit(0)
