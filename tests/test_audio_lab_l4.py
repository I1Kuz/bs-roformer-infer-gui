"""Stage L4 GUI test: AudioLabPanel presets, analyze, quick DSP, translations, and shutdown."""

from __future__ import annotations

import time
import tkinter as tk
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.audio_engine.contracts import MixerSessionRequest
from app.core.i18n import AppLanguage, set_current_language
from app.gui.widgets.audio_lab_panel import AudioLabPanel
from app.models.manager import ModelManager
from app.storage.settings import SettingsManager


class _DummyQueue:
    def cancel_all(self) -> None:
        pass


@pytest.fixture(scope="module")
def tk_root() -> Iterator[tk.Tk]:
    try:
        root = tk.Tk()
        root.withdraw()
    except tk.TclError:
        pytest.skip("No Tk display available")
    yield root
    root.destroy()


def test_audio_lab_panel_analyze_quick_dsp_presets_and_i18n(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tk_root: tk.Tk
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    wav_in = tmp_path / "voice_sample.wav"
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    sig = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(wav_in), np.stack([sig, sig], axis=1), sr, subtype="FLOAT")

    sm = SettingsManager()
    sm.settings.output_folder = str(tmp_path / "out")
    mgr = ModelManager()
    opened: list[tuple[MixerSessionRequest, str | None]] = []

    panel = AudioLabPanel(
        tk_root,
        settings_manager=sm,
        model_manager=mgr,
        queue_manager=_DummyQueue(),  # type: ignore[arg-type]
        on_open_session=lambda req, d: opened.append((req, d)),
    )
    panel.pack(fill="both", expand=True)
    try:
        tk_root.update()
        # Presets loaded from chains.json, missing models detected.
        assert len(panel._builtin_chains) == 4  # pyright: ignore[reportPrivateUsage]
        assert len(panel.steps_tree.get_children()) == 4
        assert len(panel._missing_model_ids) >= 1  # pyright: ignore[reportPrivateUsage]
        assert panel.batch_stage_var.get() is True
        assert panel.keep_inter_var.get() is False

        # Toggle Keep intermediate -> saved to settings.
        panel.keep_inter_var.set(True)
        panel._save_lab_toggles()  # pyright: ignore[reportPrivateUsage]
        assert sm.settings.lab_keep_intermediate is True

        # Switch language EN -> UK -> EN cleanly.
        set_current_language(AppLanguage.UK)
        panel.refresh_translations()
        assert "Аналізатор" in str(panel.analyzer_frame["text"])
        set_current_language(AppLanguage.EN)
        panel.refresh_translations()
        assert "Track Analyzer" in str(panel.analyzer_frame["text"])

        # Run real subprocess analysis on voice_sample.wav and pump Tk loop.
        panel.load_and_analyze_file(wav_in)
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline and panel._analyzing:  # pyright: ignore[reportPrivateUsage]
            tk_root.update()
            time.sleep(0.03)
        tk_root.update()
        assert panel._last_report is not None  # pyright: ignore[reportPrivateUsage]
        assert "LUFS:" in panel.metrics_var.get()

        # Run real Quick DSP (High-pass + Normalize -16 LUFS) -> invokes on_open_session cleanly.
        panel.chk_hp_var.set(True)
        panel.hp_hz_var.set("80")
        panel.chk_norm_var.set(True)
        panel.norm_lufs_var.set("-16.0")
        panel._start_quick_dsp()  # pyright: ignore[reportPrivateUsage]
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and panel._dsp_running:  # pyright: ignore[reportPrivateUsage]
            tk_root.update()
            time.sleep(0.03)
        tk_root.update()
        assert len(opened) == 1
        req, save_dir = opened[0]
        assert [tr.kind for tr in req.tracks] == ["original", "stem"]
        assert save_dir == str(tmp_path / "out")
        assert Path(str(req.tracks[1].path)).is_file()
    finally:
        set_current_language(AppLanguage.EN)
        panel.close()
        panel.destroy()
        tk_root.update()
