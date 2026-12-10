"""Tests for WebView2 MIXER & LAB controllers, telemetry throttling, WebApi envelopes, and cancellation."""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest

from app.audio_engine.client import PlayerEvent
from app.audio_engine.contracts import (
    AbMode,
    MixerLoadedInfo,
    MixerSessionRequest,
    PlayerTelemetry,
)
from app.audio_lab.contracts import ANALYSIS_VERSION, AudioAnalysisReport, DspStepSpec
from app.audio_lab.runner import DspSubprocessResult
from app.inference.artifacts import ArtifactStore
from app.inference.chain_runner import ChainExecutionResult, ChainProgressEvent, ChainStepRecord, ChainTrackResult
from app.inference.chains import ChainSpec
from app.inference.contracts import ExportedFileInfo, InputFingerprint, JobPhase, JobResult
from app.inference.job import Job
from app.inference.protocol import AudioExportFormat
from app.inference.queue_manager import QueueManager
from app.models.local_store import LocalModelStore
from app.models.manager import ModelManager
from app.storage.settings import SettingsManager
from app.ui_core.controller import AppController, ControllerError
from app.webui.bridge import EventPump, WebApi
from tests.test_webui_controller import MODEL_ID, FakeQueue


class FakePlayerClient:
    """In-memory mock of AudioPlayerClient tracking calls and exposing synthetic telemetry."""

    def __init__(self, *, has_original: bool = True) -> None:
        self.events: queue.Queue[PlayerEvent] = queue.Queue()
        self.is_alive: bool = False
        self.has_original: bool = has_original
        self.calls: list[tuple[str, Any]] = []
        self.last_request: MixerSessionRequest | None = None
        self.export_result: tuple[float, float] = (0.88, 1.0)

    def start(self, timeout_sec: float = 10.0) -> bool:
        _ = timeout_sec
        self.is_alive = True
        return True

    def load_session(self, request: MixerSessionRequest, *, timeout_sec: float = 60.0) -> MixerLoadedInfo:
        _ = timeout_sec
        self.is_alive = True
        self.last_request = request
        self.calls.append(("load_session", request.title))
        tracks = (
            request.tracks
            if self.has_original
            else tuple(t for t in request.tracks if t.kind != "original")
        )
        return MixerLoadedInfo(
            duration_sec=12.5,
            sample_rate=44100,
            tracks=tracks,
            waveform_peaks=(0.1, 0.5, 0.9, 0.4),
            attenuation_factor=request.attenuation_factor,
            backend_name="fake",
            warnings=(),
        )

    def play(self) -> None:
        self.calls.append(("play", None))

    def pause(self) -> None:
        self.calls.append(("pause", None))

    def stop_playback(self) -> None:
        self.calls.append(("stop_playback", None))

    def seek(self, sec: float) -> float:
        self.calls.append(("seek", sec))
        return sec

    def set_ab_mode(self, mode: AbMode) -> None:
        self.calls.append(("set_ab_mode", mode))

    def set_level_match(self, enabled: bool) -> None:
        self.calls.append(("set_level_match", enabled))

    def set_master_gain(self, gain: float) -> None:
        self.calls.append(("set_master_gain", gain))

    def set_track(
        self, track_id: str, *, gain: float | None = None, mute: bool | None = None, solo: bool | None = None
    ) -> None:
        self.calls.append(("set_track", (track_id, gain, mute, solo)))

    def set_loop(self, enabled: bool, *, start_sec: float | None = None, end_sec: float | None = None) -> None:
        self.calls.append(("set_loop", (enabled, start_sec, end_sec)))

    def export_mix(self, output_path: Path, fmt: AudioExportFormat, *, timeout_sec: float = 120.0) -> tuple[float, float]:
        _ = timeout_sec
        self.calls.append(("export_mix", (str(output_path), fmt)))
        return self.export_result

    def stop(self) -> None:
        self.is_alive = False
        self.calls.append(("stop", None))


def _make_controller(
    tmp_path: Path, *, client: FakePlayerClient | None = None
) -> tuple[AppController, FakeQueue, FakePlayerClient, list[tuple[str, dict[str, Any]]]]:
    settings_dir = tmp_path / "settings"
    settings_dir.mkdir()
    with patch("app.storage.settings.get_settings_dir", return_value=settings_dir):
        sm = SettingsManager()
    sm.settings_file = settings_dir / "settings.json"
    mm = ModelManager(
        artifact_store=ArtifactStore(tmp_path / "models" / "artifact_store", legacy_cache_dirs=[]),
        local_store=LocalModelStore(tmp_path / "models" / "custom_models"),
        include_pymss_catalog=False,
    )
    fq = FakeQueue()
    fake_client = client or FakePlayerClient()
    events: list[tuple[str, dict[str, Any]]] = []
    controller = AppController(
        settings_manager=sm,
        model_manager=mm,
        queue_manager=cast(QueueManager, cast(object, fq)),
        player_client=cast(Any, fake_client),
        emit=lambda kind, payload: events.append((kind, payload)),
    )
    return controller, fq, fake_client, events


def _wait_until(pred: Any, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.015)
    assert pred()


def test_mixer_controller_commands_validation_throttling_and_persistence(tmp_path: Path) -> None:
    ctl, fq, client, events = _make_controller(tmp_path)
    try:
        # Empty session guards.
        for fn in (
            ctl.mixer.play,
            ctl.mixer.pause,
            lambda: ctl.mixer.seek(1.0),
            lambda: ctl.mixer.set_ab("original"),
            lambda: ctl.mixer.set_track("stem:vocals", gain=1.0),
            lambda: ctl.mixer.export_mix(str(tmp_path / "out.wav")),
        ):
            with pytest.raises(ControllerError) as exc:
                _ = fn()
            assert exc.value.code == "NO_SESSION"

        # Prepare a finished job with real dummy audio files.
        orig = tmp_path / "song.wav"
        vocals = tmp_path / "vocals.wav"
        drums = tmp_path / "drums.wav"
        for f in (orig, vocals, drums):
            _ = f.write_bytes(b"RIFF0000WAVE")
        job = Job(id="job1", input_file=str(orig), output_dir=str(tmp_path), model_id=MODEL_ID)
        job.set_phase(JobPhase.PENDING)
        fq.jobs.append(job)

        with pytest.raises(ControllerError) as exc_nf:
            _ = ctl.mixer.open_job("job1")
        assert exc_nf.value.code == "JOB_NOT_FINISHED"
        with pytest.raises(ControllerError) as exc_missing:
            _ = ctl.mixer.open_job("nope")
        assert exc_missing.value.code == "JOB_NOT_FOUND"

        job.set_phase(JobPhase.FINISHED)
        job.result = JobResult(
            job_id="job1",
            status="Finished",
            output_dir=str(tmp_path),
            manifest_path=str(tmp_path / "manifest.json"),
            resolved_device="cpu",
            resolved_options={},
            source_sample_rate=44100,
            processing_sample_rate=44100,
            export_sample_rate=44100,
            attenuation_factor=0.85,
            skipped_existing=False,
            reused_from_job_id=None,
            created_files=(
                ExportedFileInfo("vocals", "stem", str(vocals), "WAV 24-bit", 44100, 2, 1000, 0.8, 12),
                ExportedFileInfo("drums", "stem", str(drums), "WAV 24-bit", 44100, 2, 1000, 0.7, 12),
            ),
            existing_files=(),
            warnings=(),
        )

        _ = ctl.mixer.open_job("job1")
        _wait_until(lambda: ctl.mixer.state()["has_session"])
        st = ctl.mixer.state()
        assert len(st["tracks"]) == 2
        assert st["has_original"] is True
        assert st["attenuation_factor"] == pytest.approx(0.85)

        # Commands & validations.
        assert ctl.mixer.play()["playing"] is True
        assert ctl.mixer.seek(999.0)["position_sec"] == 12.5
        assert ctl.mixer.set_ab("original")["ab_mode"] == "original"
        with pytest.raises(ControllerError):
            _ = ctl.mixer.set_ab("bogus")

        assert ctl.mixer.set_track("stem:vocals", gain=1.25, solo=True)["tracks"][0]["gain"] == pytest.approx(1.25)
        with pytest.raises(ControllerError) as bad_trk:
            _ = ctl.mixer.set_track("stem:unknown", gain=1.0)
        assert bad_trk.value.code == "UNKNOWN_TRACK"
        for bad_gain in (-0.1, 1.6, float("nan"), True):
            with pytest.raises(ControllerError) as bad_g:
                _ = ctl.mixer.set_track("stem:vocals", gain=bad_gain)
            assert bad_g.value.code == "INVALID_GAIN"

        # Master + Level match persistence to SettingsManager.
        _ = ctl.mixer.set_master(0.65)
        _ = ctl.mixer.set_level_match(False)
        assert ctl.settings.preview_master_volume == pytest.approx(0.65)
        assert ctl.settings.preview_level_match is False
        reloaded = json.loads(ctl.settings_manager.settings_file.read_text(encoding="utf-8"))
        assert reloaded["preview_master_volume"] == pytest.approx(0.65)
        assert reloaded["preview_level_match"] is False

        # Loop bounds validation.
        _ = ctl.mixer.set_loop(True, start_sec=2.0, end_sec=8.0)
        with pytest.raises(ControllerError) as bad_loop:
            _ = ctl.mixer.set_loop(True, start_sec=5.0, end_sec=5.05)
        assert bad_loop.value.code == "INVALID_LOOP"

        # Telemetry throttling: 5 rapid frames inside < 40 ms produce only 1 telemetry emit until interval passes.
        events.clear()
        for pos in (1.0, 1.1, 1.2, 1.3, 1.4):
            client.events.put(
                PlayerEvent(
                    kind="telemetry",
                    telemetry=PlayerTelemetry(
                        position_sec=pos,
                        duration_sec=12.5,
                        playing=True,
                        ab_mode="original",
                        level_match=False,
                        master_gain=0.65,
                        track_peaks={"stem:vocals": 0.77},
                        master_peak_l=0.6,
                        master_peak_r=0.5,
                        clipped=False,
                    ),
                )
            )
            ctl.pump()
        mixer_evs = [e for e in events if e[0] == "mixer"]
        assert len(mixer_evs) == 1
        assert mixer_evs[0][1]["position_sec"] == pytest.approx(1.0)

        # After throttling window, latest telemetry arrives immediately; ended transitions playing -> False.
        time.sleep(0.05)
        client.events.put(
            PlayerEvent(
                kind="telemetry",
                telemetry=PlayerTelemetry(
                    position_sec=1.9,
                    duration_sec=12.5,
                    playing=True,
                    ab_mode="original",
                    level_match=False,
                    master_gain=0.65,
                    track_peaks={"stem:vocals": 0.42},
                    master_peak_l=0.3,
                    master_peak_r=0.3,
                    clipped=False,
                ),
            )
        )
        ctl.pump()
        assert events[-1][1]["position_sec"] == pytest.approx(1.9)

        client.events.put(PlayerEvent(kind="ended"))
        ctl.pump()
        assert ctl.mixer.state()["playing"] is False

        # Export mix + invalid format guard.
        res = ctl.mixer.export_mix(str(tmp_path / "final.flac"))
        assert res["format"] == AudioExportFormat.FLAC.value
        with pytest.raises(ControllerError) as bad_fmt:
            _ = ctl.mixer.export_mix(str(tmp_path / "final.wav"), fmt="OGG_BOGUS")
        assert bad_fmt.value.code == "INVALID_FORMAT"
    finally:
        ctl.close()


def test_lab_controller_analyze_dsp_chains_and_cancel(tmp_path: Path) -> None:
    ctl, _fq, _client, _events = _make_controller(tmp_path)
    try:
        audio_in = tmp_path / "track.wav"
        _ = audio_in.write_bytes(b"RIFF0000WAVE")
        fake_fp = InputFingerprint(size_bytes=12, sha256="a" * 64)
        fake_report = AudioAnalysisReport(
            analysis_version=ANALYSIS_VERSION,
            file_path=str(audio_in),
            input_fingerprint=fake_fp,
            duration_sec=60.0,
            sample_rate=44100,
            channels=2,
            integrated_lufs=-14.2,
            short_term_max_lufs=-10.0,
            lra_lu=5.5,
            rms_dbfs=-16.0,
            sample_peak_dbfs=-0.3,
            true_peak_dbtp=0.1,
            clipped_samples=2,
            dc_offset=0.0,
            bpm=120.0,
            bpm_confidence=0.9,
            musical_key="C major",
            camelot_key="8B",
            key_confidence=0.8,
            leading_silence_sec=0.5,
            trailing_silence_sec=0.0,
        )

        # Fake analyzer, DSP runner, and ChainRunner.
        ctl.lab._analyze_fn = lambda p, **kw: fake_report  # pyright: ignore[reportPrivateUsage]

        def _fake_dsp(
            in_path: Path,
            steps: Sequence[DspStepSpec],
            out_path: Path,
            *,
            export_format: AudioExportFormat = AudioExportFormat.WAV_24,
        ) -> DspSubprocessResult:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            _ = out_path.write_bytes(b"RIFFDSP")
            return DspSubprocessResult(out_path, 44100, 60.0, -1.0, -1.0, -14.0, len(steps))

        ctl.lab._dsp_fn = _fake_dsp  # pyright: ignore[reportPrivateUsage]

        with pytest.raises(ControllerError):
            _ = ctl.lab.analyze(str(tmp_path / "missing.wav"))

        _ = ctl.lab.analyze(str(audio_in))
        _wait_until(lambda: not ctl.lab.state()["analyzing"])
        lab_st = ctl.lab.state()
        assert lab_st["report"]["bpm"] == 120.0
        assert set(lab_st["report"]["warnings"]) == {"clipping", "edge_silence"}

        # Quick DSP opens A/B session in MixerController.
        dsp_out = ctl.lab.run_quick_dsp(
            str(audio_in),
            [{"operation": "loudness_normalize", "params": {"target_lufs": -14.0, "true_peak_ceiling_dbtp": -1.0}}],
            output_dir=str(tmp_path),
            open_in_mixer=True,
        )
        assert Path(dsp_out["output_path"]).is_file()
        _wait_until(lambda: ctl.mixer.state()["has_session"])

        # Chain validation & CRUD.
        chains = ctl.lab.list_chains()
        assert len(chains["chains"]) == 4
        assert any(m["id"] == MODEL_ID for m in chains["available_models"])

        bad_spec = {
            "schema_version": 1,
            "id": "bad_1",
            "name": "Bad",
            "steps": [{"kind": "separate", "step_id": "s1", "model_id": MODEL_ID, "stem_selector": "nonexistent"}],
        }
        val = ctl.lab.validate_chain(bad_spec)
        assert val["valid"] is False
        assert val["step_statuses"][0]["status"] == "invalid"

        with pytest.raises(ControllerError) as ro_err:
            _ = ctl.lab.delete_chain("clean_studio_vocal")
        assert ro_err.value.code == "BUILTIN_READONLY"

        custom_spec = {
            "schema_version": 1,
            "id": "user_hp_norm",
            "name": "User HP+Norm",
            "steps": [
                {"kind": "dsp", "step_id": "hp1", "dsp": {"operation": "highpass", "params": {"cutoff_hz": 80.0}}},
                {
                    "kind": "dsp",
                    "step_id": "norm1",
                    "dsp": {"operation": "loudness_normalize", "params": {"target_lufs": -16.0}},
                },
            ],
        }
        after_save = ctl.lab.save_chain(custom_spec)
        assert any(c["id"] == "user_hp_norm" and not c["builtin"] for c in after_save["chains"])
        with pytest.raises(ControllerError) as dup_builtin:
            _ = ctl.lab.save_chain({**custom_spec, "id": "clean_studio_vocal"})
        assert dup_builtin.value.code == "BUILTIN_READONLY"

        # Fake ChainRunner supporting both immediate completion and cancellation.
        block_ev = threading.Event()
        started_ev = threading.Event()

        class _FakeRunner:
            def run_chain(
                self,
                chain: ChainSpec,
                input_files: Sequence[Path],
                output_dir: Path,
                *,
                offline_mode: bool | None = None,
                cancel_event: threading.Event | None = None,
                on_progress: Any = None,
            ) -> ChainExecutionResult:
                _ = offline_mode
                started_ev.set()
                if block_ev.is_set() and cancel_event is not None:
                    while not cancel_event.is_set():
                        time.sleep(0.01)
                    raise RuntimeError("cancelled")
                on_progress(ChainProgressEvent(0, len(chain.steps), chain.steps[0].step_id, 0, 1, "Processing"))
                out_f = output_dir / f"{input_files[0].stem}__out.wav"
                out_f.parent.mkdir(parents=True, exist_ok=True)
                _ = out_f.write_bytes(b"RIFFFINAL")
                tr = ChainTrackResult(
                    input_file=input_files[0],
                    final_output=out_f,
                    manifest_path=output_dir / "out.chain_manifest.json",
                    step_records=(ChainStepRecord(0, "hp1", "dsp", "highpass", str(input_files[0]), str(out_f)),),
                    intermediate_files=(),
                )
                return ChainExecutionResult(run_id="r1", chain=chain, track_results=(tr,), staging_dir=output_dir)

        ctl.lab._chain_runner_factory = lambda _q, _m, _s: _FakeRunner()  # type: ignore[PrivateUsage,assignment]

        _ = ctl.lab.run_chain("user_hp_norm", [str(audio_in)], output_dir=str(tmp_path / "chain_out"))
        _wait_until(lambda: not ctl.lab.state()["chain_running"])
        assert len(ctl.lab.state()["chain_results"]) == 1
        _ = ctl.lab.open_result_in_mixer(0)
        _wait_until(lambda: ctl.mixer.state()["title"] == "track")

        # Cancel mid-chain invokes QueueManager.cancel_all().
        block_ev.set()
        started_ev.clear()
        _ = ctl.lab.run_chain("user_hp_norm", [str(audio_in)], output_dir=str(tmp_path / "chain_out2"))
        _wait_until(started_ev.is_set)
        canceled = ctl.lab.cancel()
        assert canceled["chain_running"] is False

        after_del = ctl.lab.delete_chain("user_hp_norm")
        assert not any(c["id"] == "user_hp_norm" for c in after_del["chains"])
    finally:
        ctl.close()


def test_web_api_and_event_pump_for_mixer_and_lab(tmp_path: Path) -> None:
    ctl, _fq, _client, _events = _make_controller(tmp_path)
    api = WebApi(ctl)
    pump = EventPump(ctl)
    try:
        assert api.mixer_state()["ok"] is True
        assert api.lab_state()["ok"] is True
        assert api.lab_list_chains()["ok"] is True

        bad_play = api.mixer_play()
        assert bad_play["ok"] is False and bad_play["error"]["code"] == "NO_SESSION"

        bad_track = api.mixer_set_ab("invalid")
        assert bad_track["ok"] is False and bad_track["error"]["code"] == "INVALID_AB_MODE"

        bad_lab = api.lab_analyze(str(tmp_path / "does_not_exist.wav"))
        assert bad_lab["ok"] is False and bad_lab["error"]["code"] == "FILE_NOT_FOUND"

        bad_upd = api.lab_update_settings(batch_by_stage="yes")  # type: ignore[arg-type]
        assert bad_upd["ok"] is False and bad_upd["error"]["code"] == "INVALID_SETTING"

        # EventPump coalesces multiple mixer & lab snapshots to latest only.
        for pos in (1.0, 2.0, 3.0):
            pump.emit("mixer", {"position_sec": pos})
        for pct in (0, 1):
            pump.emit("lab", {"step_index": pct})
        batch = pump.drain()
        assert [ev["kind"] for ev in batch] == ["mixer", "lab"]
        assert batch[0]["payload"]["position_sec"] == 3.0
        assert batch[1]["payload"]["step_index"] == 1
    finally:
        ctl.close()
