"""Stages P1-P2 controller tests: MixerController A/B/solo/mute/telemetry and BenchController A/B hook."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import soundfile as sf

from app.audio_engine.client import PlayerEvent
from app.audio_engine.contracts import MixerSessionRequest, PlayerTelemetry, TrackSource
from app.inference.artifacts import ArtifactStore
from app.inference.queue_manager import QueueManager
from app.models.local_store import LocalModelStore
from app.models.manager import ModelManager
from app.storage.settings import SettingsManager
from app.ui_core.bench import BenchController
from app.ui_core.controller import AppController
from tests.test_model_hub_m4 import _FakeQueue
from tests.test_phase3_adapter_and_pipeline import _make_roformer_spec


class _BenchFakeQueue(_FakeQueue):
    def __init__(self) -> None:
        super().__init__(set())
        self.jobs: list[Any] = []
        self.is_running: bool = False

    def stop(self) -> None:
        return None

    def cancel_all(self) -> None:
        self.is_running = False


def _make_app(tmp_path: Path) -> AppController:
    settings_dir = tmp_path / "settings"
    settings_dir.mkdir(parents=True, exist_ok=True)
    with patch("app.storage.settings.get_settings_dir", return_value=settings_dir):
        sm = SettingsManager()
    sm.settings_file = settings_dir / "settings.json"
    mm = ModelManager(
        artifact_store=ArtifactStore(tmp_path / "models" / "store", legacy_cache_dirs=[]),
        local_store=LocalModelStore(tmp_path / "models" / "local"),
        include_pymss_catalog=False,
    )
    return AppController(
        settings_manager=sm,
        model_manager=mm,
        queue_manager=cast(QueueManager, cast(object, _BenchFakeQueue())),
    )


def test_stem_mixer_controller_loads_6stems_and_handles_ab_solo_mute_telemetry(tmp_path: Path) -> None:
    orig = tmp_path / "orig.wav"
    stems = {name: tmp_path / f"{name}.wav" for name in ("drums", "bass", "other", "vocals", "guitar", "piano")}
    for p in (orig, *stems.values()):
        sf.write(str(p), np.full((4410, 2), 0.15, dtype=np.float32), 44100, subtype="FLOAT")

    ctl = _make_app(tmp_path)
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
        _ = ctl.mixer.open_session(req, default_save_dir=str(tmp_path))
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ctl.mixer.state()["has_session"]:
            time.sleep(0.02)

        st = ctl.mixer.state()
        assert len(st["tracks"]) == 6
        assert st["attenuation_factor"] == 0.75
        assert st["has_original"] is True

        st_ab = ctl.mixer.set_ab("original")
        assert st_ab["ab_mode"] == "original"
        st_solo = ctl.mixer.set_track("stem:vocals", solo=True)
        assert next(t for t in st_solo["tracks"] if t["track_id"] == "stem:vocals")["solo"] is True
        st_mute = ctl.mixer.set_track("stem:drums", mute=True)
        assert next(t for t in st_mute["tracks"] if t["track_id"] == "stem:drums")["mute"] is True

        ctl.mixer.client.events.put_nowait(
            PlayerEvent(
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
        ctl.mixer.pump()
        tel_st = ctl.mixer.state()
        assert tel_st["clipped"] is True
        assert next(t for t in tel_st["tracks"] if t["track_id"] == "stem:vocals")["peak"] == 0.42

        _ = ctl.mixer.set_level_match(False)
        assert ctl.settings.preview_level_match is False
    finally:
        ctl.close()


def test_benchmark_controller_keep_outputs_and_open_in_mixer(tmp_path: Path) -> None:
    inp = tmp_path / "track.wav"
    sf.write(str(inp), np.zeros((4, 2), dtype=np.float32), 44100, subtype="FLOAT")
    spec = _make_roformer_spec(spec_id="bs_roformer.dlg_bench")
    ctl = _make_app(tmp_path)
    ctl.model_manager.specs[spec.id] = spec
    bench: BenchController = ctl.bench
    work_dir: Path | None = None
    try:
        _ = bench.run([spec.id], str(inp), warmup=False, keep_outputs=True)
        work_dir = bench._work_dir  # pyright: ignore[reportPrivateUsage]
        assert work_dir is not None

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and bench.state()["running"]:
            time.sleep(0.02)

        st = bench.state()
        assert st["outcomes"][0]["has_manifest"] is True
        _ = bench.open_outcome_in_mixer(spec.id)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ctl.mixer.state()["has_session"]:
            time.sleep(0.02)
        assert ctl.mixer.state()["has_session"] is True
    finally:
        ctl.close()
    if work_dir is not None:
        assert not work_dir.exists()
