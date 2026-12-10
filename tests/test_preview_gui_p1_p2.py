"""Stages P1-P2 GUI tests: StemMixerPanel controls/A-B/telemetry and BenchmarkDialog A/B hook."""

from __future__ import annotations

import contextlib
import queue
import sys
import time
import tkinter as tk
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.audio_engine.client import AudioPlayerClient
from app.audio_engine.contracts import MixerSessionRequest, PlayerTelemetry, TrackSource
from app.gui.dialogs.benchmark_dialog import BenchmarkDialog
from app.gui.widgets.stem_mixer_panel import StemMixerPanel, format_timecode
from app.inference.contracts import ArtifactPolicy, DevicePolicy, InferenceDevice
from app.models.benchmarks import BenchmarkStore
from tests.test_model_hub_m4 import _FakeQueue
from tests.test_phase3_adapter_and_pipeline import _make_roformer_spec


@pytest.fixture(scope="module")
def tk_root() -> Iterator[tk.Tk]:
    try:
        root = tk.Tk()
        root.withdraw()
    except tk.TclError:
        pytest.skip("No Tk display available")
    yield root
    root.destroy()


def test_stem_mixer_panel_loads_6stems_and_handles_ab_solo_mute_telemetry(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    orig = tmp_path / "orig.wav"
    stems = {name: tmp_path / f"{name}.wav" for name in ("drums", "bass", "other", "vocals", "guitar", "piano")}
    for p in (orig, *stems.values()):
        sf.write(str(p), np.full((4410, 2), 0.15, dtype=np.float32), 44100, subtype="FLOAT")

    client = AudioPlayerClient(python_exe=Path(sys.executable))
    saved_prefs: list[tuple[float, bool]] = []
    panel = StemMixerPanel(
        tk_root,
        client=client,
        on_settings_changed=lambda v, lm: saved_prefs.append((v, lm)),
    )
    panel.pack()
    try:
        req = MixerSessionRequest(
            title="6-Stem Demo",
            model_name="HTDemucs 6-Stem",
            tracks=(
                TrackSource("original", "Original", "original", str(orig)),
                *(TrackSource(f"stem:{n}", n, "stem", str(p)) for n, p in stems.items()),
            ),
            attenuation_factor=0.75,
        )
        panel.load_session(req, default_save_dir=str(tmp_path))
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not panel._strips:  # pyright: ignore[reportPrivateUsage]
            panel.poll_player_events()
            tk_root.update()
            time.sleep(0.02)

        assert len(panel._strips) == 6  # pyright: ignore[reportPrivateUsage]
        assert "Atten" in panel.atten_var.get()
        assert str(panel.btn_ab["state"]) == "normal"

        # Toggle A/B and Solo/Mute
        panel._toggle_ab()  # pyright: ignore[reportPrivateUsage]
        assert panel._ab_mode == "original"  # pyright: ignore[reportPrivateUsage]
        panel._toggle_solo("stem:vocals")  # pyright: ignore[reportPrivateUsage]
        assert panel._strips["stem:vocals"].solo_var.get() is True  # pyright: ignore[reportPrivateUsage]
        panel._toggle_mute("stem:drums")  # pyright: ignore[reportPrivateUsage]
        assert panel._strips["stem:drums"].mute_var.get() is True  # pyright: ignore[reportPrivateUsage]

        # Apply telemetry event
        client.events.put_nowait(
            __import__("app.audio_engine.client", fromlist=["PlayerEvent"]).PlayerEvent(
                kind="telemetry",
                telemetry=PlayerTelemetry(
                    position_sec=0.05,
                    duration_sec=0.1,
                    playing=True,
                    ab_mode="mix",
                    level_match=True,
                    master_gain=0.9,
                    track_peaks={"stem:vocals": 0.42},
                    master_peak_l=0.42,
                    master_peak_r=0.42,
                    clipped=True,
                ),
            )
        )
        panel.poll_player_events()
        assert format_timecode(0.05) in panel.time_var.get()
        assert panel.clip_var.get() != ""
        assert int(panel._strips["stem:vocals"].meter["value"]) == 42  # pyright: ignore[reportPrivateUsage]

        panel.level_match_var.set(False)
        panel._on_level_match_changed()  # pyright: ignore[reportPrivateUsage]
        assert saved_prefs and saved_prefs[-1][1] is False
    finally:
        panel.shutdown()
        panel.destroy()


def test_benchmark_dialog_keep_outputs_and_open_in_mixer(tmp_path: Path, tk_root: tk.Tk) -> None:
    inp = tmp_path / "track.wav"
    sf.write(str(inp), np.zeros((4, 2), dtype=np.float32), 44100, subtype="FLOAT")
    spec = _make_roformer_spec(spec_id="bs_roformer.dlg_bench")
    task = __import__("app.inference.benchmark_runner", fromlist=["BenchmarkTask"]).BenchmarkTask(
        spec,
        {"chunk_preset": "big", "roformer_overlap": 2},
        DevicePolicy(requested_device=InferenceDevice.CUDA),
        ArtifactPolicy(offline_mode=True),
    )
    opened: list[tuple[Path, Path | None]] = []
    dlg = BenchmarkDialog(
        tk_root,
        tasks=[task],
        queue_manager=_FakeQueue(set()),
        store=BenchmarkStore(tmp_path / "b.json"),
        is_queue_busy=lambda: False,
        on_open_in_mixer=lambda m, o: opened.append((m, o)),
    )
    bench_dir: Path | None = None
    try:
        dlg.input_var.set(str(inp))
        dlg.warmup_var.set(False)
        dlg.keep_outputs_var.set(True)
        dlg._run()  # pyright: ignore[reportPrivateUsage]
        bench_dir = dlg._work_dir  # pyright: ignore[reportPrivateUsage]
        assert bench_dir is not None

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and (dlg.running or not dlg._outcomes):  # pyright: ignore[reportPrivateUsage]
            with contextlib.suppress(queue.Empty):
                dlg._poll()  # pyright: ignore[reportPrivateUsage]
            tk_root.update()
            time.sleep(0.02)

        _ = dlg.tree.selection_set(spec.id)
        dlg._update_mixer_btn()  # pyright: ignore[reportPrivateUsage]
        assert str(dlg.btn_open_mixer["state"]) == "normal"
        dlg._open_selected_in_mixer()  # pyright: ignore[reportPrivateUsage]
        assert len(opened) == 1 and opened[0][0].is_file() and opened[0][1] == inp
    finally:
        dlg._close()  # pyright: ignore[reportPrivateUsage]
    if bench_dir is not None:
        assert not bench_dir.exists()
