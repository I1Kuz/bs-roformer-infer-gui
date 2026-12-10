"""MS4: add-on registry, isolated install lifecycle (fake command runner) and out-of-process execution."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.audio_lab.contracts import DspStepSpec
from app.audio_lab.dsp import DspProcessingError, apply_dsp_step
from app.models import addons as addons_mod
from app.models.addons import (
    ADDONS,
    AddonError,
    AddonManager,
    AddonState,
    addon_python,
    get_addon_spec,
    install_commands,
    is_addon_ready,
)


def _fake_runner(root: Path, *, fail_on: int | None = None, block: threading.Event | None = None) -> tuple[Any, list[list[str]]]:
    calls: list[list[str]] = []

    def run(cmd: list[str], on_line: Callable[[str], None], cancel: threading.Event) -> int:
        calls.append(cmd)
        on_line(f"running {len(calls)}")
        if block is not None:
            while not block.is_set():
                if cancel.is_set():
                    return 1
                block.wait(0.01)
        if fail_on is not None and len(calls) == fail_on:
            return 2
        if "venv" in cmd:  # simulate venv creation
            py = Path(cmd[-1]) / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            py.parent.mkdir(parents=True, exist_ok=True)
            _ = py.write_bytes(b"")
        return 0

    return run, calls


def test_registry_is_consistent() -> None:
    ids = [a.id for a in ADDONS]
    assert len(ids) == len(set(ids))
    for a in ADDONS:
        assert a.packages and all("==" in p or ">=" in p for p in a.packages)
        d = a.to_dict()
        assert d["copyleft"] == a.license.startswith("GPL")
        for op in a.operations:
            assert (Path(addons_mod.__file__).parent / "addon_scripts" / f"{op}.py").is_file()
    with pytest.raises(AddonError):
        _ = get_addon_spec("nope")


def test_install_commands_prefer_uv(tmp_path: Path) -> None:
    spec = get_addon_spec("matchering")
    with_uv = install_commands(spec, tmp_path, uv=Path("uv.exe"), base_python=Path("py.exe"))
    assert with_uv[0][:4] == ["uv.exe", "venv", "--python", "3.11"]
    assert "matchering==2.0.6" in with_uv[1]
    no_uv = install_commands(spec, tmp_path, uv=None, base_python=Path("py.exe"))
    assert no_uv[0][:3] == ["py.exe", "-m", "venv"]
    assert no_uv[1][1:4] == ["-m", "pip", "install"]


def test_install_lifecycle_ready_and_uninstall(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []
    runner, calls = _fake_runner(tmp_path)
    mgr = AddonManager(root=tmp_path, emit=lambda k, p: events.append(p), runner=runner, uv_finder=lambda: Path("uv"))
    assert mgr.state_of("matchering") == AddonState.NOT_INSTALLED
    _ = mgr.install("matchering")
    mgr.wait()
    assert len(calls) == 2
    assert mgr.state_of("matchering") == AddonState.READY
    assert is_addon_ready("matchering", tmp_path)
    marker = json.loads((tmp_path / "matchering" / "addon.json").read_text(encoding="utf-8"))
    assert marker["packages"] == ["matchering==2.0.6"]
    assert events[0]["kind"] == "started" and events[-1] == {"kind": "done", "addon_id": "matchering", "ok": True, "error": ""}
    assert any(e.get("line") == "running 1" for e in events)
    with pytest.raises(AddonError) as again:
        _ = mgr.install("matchering")
    assert again.value.code == "ALREADY_INSTALLED"

    # A registry pin change invalidates the install.
    (tmp_path / "matchering" / "addon.json").write_text(json.dumps({"packages": ["matchering==1.0"]}), encoding="utf-8")
    assert not is_addon_ready("matchering", tmp_path)

    listing = mgr.uninstall("matchering")
    assert not (tmp_path / "matchering").exists()
    assert next(a for a in listing["addons"] if a["id"] == "matchering")["state"] == "not_installed"


def test_failed_install_cleans_up_and_reports_error(tmp_path: Path) -> None:
    runner, _calls = _fake_runner(tmp_path, fail_on=2)
    mgr = AddonManager(root=tmp_path, runner=runner, uv_finder=lambda: None, base_python=lambda: Path("py.exe"))
    _ = mgr.install("pedalboard")
    mgr.wait()
    assert mgr.state_of("pedalboard") == AddonState.ERROR
    assert not (tmp_path / "pedalboard").exists()
    item = next(a for a in mgr.list_addons()["addons"] if a["id"] == "pedalboard")
    assert "exit code 2" in item["error"]


def test_cancel_and_busy(tmp_path: Path) -> None:
    block = threading.Event()
    runner, _calls = _fake_runner(tmp_path, block=block)
    mgr = AddonManager(root=tmp_path, runner=runner, uv_finder=lambda: Path("uv"))
    _ = mgr.install("audiosr")
    assert mgr.state_of("audiosr") == AddonState.INSTALLING
    with pytest.raises(AddonError) as busy:
        _ = mgr.install("matchering")
    assert busy.value.code == "BUSY"
    with pytest.raises(AddonError):
        _ = mgr.uninstall("audiosr")
    _ = mgr.cancel_install()
    mgr.wait()
    assert mgr.state_of("audiosr") == AddonState.NOT_INSTALLED  # cancel is not an error
    assert not (tmp_path / "audiosr").exists()


def test_addon_step_without_install_fails_cleanly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(addons_mod, "addons_root", lambda: tmp_path)
    audio = np.zeros((4410, 2), dtype=np.float32)
    step = DspStepSpec.from_dict({"operation": "vst3_fx", "params": {"plugin_path": "x.vst3"}})
    with pytest.raises(DspProcessingError) as exc:
        _ = apply_dsp_step(audio, 44100, step)
    assert exc.value.code == "ADDON_NOT_INSTALLED"


def test_addon_step_runs_out_of_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Uses the test interpreter as a stand-in add-on venv and a stand-in script that halves the gain."""
    monkeypatch.setattr(addons_mod, "addons_root", lambda: tmp_path)
    monkeypatch.setattr(addons_mod, "addon_python", lambda addon_id, root=None: Path(sys.executable))
    monkeypatch.setattr(addons_mod, "is_addon_ready", lambda addon_id, root=None: True)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "vst3_fx.py").write_text(
        "import json, sys\n"
        "import soundfile as sf\n"
        "job = json.load(open(sys.argv[1], encoding='utf-8'))\n"
        "a, sr = sf.read(job['input'], dtype='float32', always_2d=True)\n"
        "sf.write(job['output'], a * float(job['params']['mix']) * 0.5, sr, subtype='FLOAT')\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(addons_mod, "_SCRIPTS_DIR", scripts)
    audio = np.full((44100, 2), 0.4, dtype=np.float32)
    step = DspStepSpec.from_dict({"operation": "vst3_fx", "params": {"plugin_path": "x.vst3", "mix": 1.0}})
    out = apply_dsp_step(audio, 44100, step)
    assert out.shape[1] == 2
    assert out.shape[0] == 44100
    assert float(np.median(out[1000:-1000])) == pytest.approx(0.2, abs=0.01)


def test_addon_python_path_layout(tmp_path: Path) -> None:
    py = addon_python("matchering", tmp_path)
    assert py.parent.parent.name == "venv"
