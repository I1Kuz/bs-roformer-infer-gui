"""Stage L4 controller test: LabController presets, analyze, quick DSP, translations, and shutdown."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from app.core.i18n import AppLanguage, get_translations, set_current_language
from app.inference.artifacts import ArtifactStore
from app.inference.queue_manager import QueueManager
from app.models.local_store import LocalModelStore
from app.models.manager import ModelManager
from app.storage.settings import SettingsManager
from app.ui_core.controller import AppController
from tests.test_webui_controller import FakeQueue
from tests.test_webui_mixer_lab import FakePlayerClient


def test_audio_lab_controller_analyze_quick_dsp_presets_and_i18n(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    wav_in = tmp_path / "voice_sample.wav"
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    sig = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(wav_in), np.stack([sig, sig], axis=1), sr, subtype="FLOAT")

    settings_dir = tmp_path / "settings"
    settings_dir.mkdir(parents=True, exist_ok=True)
    with patch("app.storage.settings.get_settings_dir", return_value=settings_dir):
        sm = SettingsManager()
    sm.settings_file = settings_dir / "settings.json"
    sm.settings.output_folder = str(tmp_path / "out")

    mgr = ModelManager(
        artifact_store=ArtifactStore(tmp_path / "models" / "artifact_store", legacy_cache_dirs=[]),
        local_store=LocalModelStore(tmp_path / "models" / "custom_models"),
    )
    fake_client = FakePlayerClient()
    ctl = AppController(
        settings_manager=sm,
        model_manager=mgr,
        queue_manager=cast(QueueManager, cast(object, FakeQueue())),
        player_client=cast(Any, fake_client),
    )
    try:
        chains_payload = ctl.lab.list_chains()
        chains = chains_payload["chains"]
        assert len([c for c in chains if c["builtin"]]) == 8
        assert len(chains[0]["steps"]) == 4
        assert len(chains[0]["validation"]["missing_model_ids"]) >= 1
        assert sm.settings.lab_batch_by_stage is True
        assert sm.settings.lab_keep_intermediate is False

        # Toggle Keep intermediate -> saved to settings.
        _ = ctl.lab.update_settings(keep_intermediate=True)
        assert sm.settings.lab_keep_intermediate is True

        # Switch language EN -> UK -> EN cleanly.
        set_current_language(AppLanguage.UK)
        assert "Аналізатор" in get_translations().lab.analyzer_frame
        set_current_language(AppLanguage.EN)
        assert "Track Analyzer" in get_translations().lab.analyzer_frame

        # Run real subprocess analysis on voice_sample.wav.
        _ = ctl.lab.analyze(str(wav_in))
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline and ctl.lab.state()["analyzing"]:
            time.sleep(0.03)
        st = ctl.lab.state()
        assert st["analysis_error"] == ""
        assert st["report"] is not None
        assert isinstance(st["report"]["integrated_lufs"], float)

        # Run real Quick DSP (High-pass + Normalize -16 LUFS) -> opens session in Mixer.
        dsp_res = ctl.lab.run_quick_dsp(
            str(wav_in),
            [
                {"operation": "highpass", "params": {"cutoff_hz": 80.0}},
                {"operation": "loudness_normalize", "params": {"target_lufs": -16.0}},
            ],
            open_in_mixer=True,
        )
        out_path = Path(str(dsp_res["output_path"]))
        assert out_path.is_file()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ctl.mixer.state()["has_session"]:
            time.sleep(0.03)
        req = fake_client.last_request
        assert req is not None
        assert [tr.kind for tr in req.tracks] == ["original", "stem"]
        assert str(req.tracks[1].path) == str(out_path)
    finally:
        set_current_language(AppLanguage.EN)
        ctl.close()
