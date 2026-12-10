"""Tests for WebView2 BENCH controller, WebApi envelopes, and EventPump coalescing."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest

from app.inference.artifacts import ArtifactStore
from app.inference.benchmark_runner import BenchmarkOutcome, BenchmarkTask
from app.inference.contracts import SCHEMA_VERSION, ExportedFileInfo, InputFingerprint, PublishManifest
from app.inference.queue_manager import QueueManager
from app.models.benchmarks import BenchmarkStore
from app.models.contracts import BenchmarkRecord
from app.models.local_store import LocalModelStore
from app.models.manager import ModelManager
from app.storage.settings import SettingsManager
from app.ui_core.bench import BenchController
from app.ui_core.controller import AppController
from app.ui_core.errors import ControllerError
from app.webui.bridge import EventPump, WebApi
from tests.test_webui_controller import MODEL_ID, FakeQueue
from tests.test_webui_mixer_lab import FakePlayerClient


def _make_controller(
    tmp_path: Path,
    *,
    fake_client: FakePlayerClient | None = None,
) -> tuple[AppController, FakeQueue, FakePlayerClient, list[tuple[str, dict[str, Any]]]]:
    settings_dir = tmp_path / "settings"
    settings_dir.mkdir(exist_ok=True)
    with patch("app.storage.settings.get_settings_dir", return_value=settings_dir):
        sm = SettingsManager()
    sm.settings_file = settings_dir / "settings.json"
    mm = ModelManager(
        artifact_store=ArtifactStore(tmp_path / "models" / "artifact_store", legacy_cache_dirs=[]),
        local_store=LocalModelStore(tmp_path / "models" / "custom_models"),
        include_pymss_catalog=False,
    )
    fq = FakeQueue()
    client = fake_client or FakePlayerClient()
    events: list[tuple[str, dict[str, Any]]] = []
    ctl = AppController(
        settings_manager=sm,
        model_manager=mm,
        queue_manager=cast(QueueManager, cast(object, fq)),
        player_client=cast(Any, client),
        emit=lambda kind, payload: events.append((kind, payload)),
    )
    return ctl, fq, client, events


def _wait_until(pred: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.015)
    assert pred()


def _write_manifest(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    vocals = folder / "vocals.wav"
    vocals.write_bytes(b"RIFF0000WAVEfmt ")
    manifest = PublishManifest(
        schema_version=SCHEMA_VERSION,
        job_id="bench-job-1",
        committed_at="2026-12-10T12:00:00Z",
        request_digest="a" * 64,
        result_compat_digest="b" * 64,
        spec_digest="c" * 64,
        model_id=MODEL_ID,
        revision="main",
        resolved_device="cuda:0",
        resolved_options={"precision": "fp16"},
        input_fingerprint=InputFingerprint(size_bytes=16, sha256="d" * 64),
        source_sample_rate=44100,
        processing_sample_rate=44100,
        export_sample_rate=44100,
        attenuation_factor=1.0,
        created_files=(
            ExportedFileInfo(
                stem="vocals",
                kind="stem",
                path=str(vocals),
                format="WAV 24-bit",
                sample_rate=44100,
                channels=2,
                duration_samples=44100,
                peak=0.8,
                size_bytes=vocals.stat().st_size,
            ),
        ),
    )
    manifest_path = folder / "manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
    return manifest_path


def test_bench_controller_validation_guards(tmp_path: Path) -> None:
    ctl, fq, _client, _events = _make_controller(tmp_path)
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    try:
        with pytest.raises(ControllerError) as exc:
            _ = ctl.bench.set_input_file(str(tmp_path / "missing.wav"))
        assert exc.value.code == "FILE_NOT_FOUND"

        with pytest.raises(ControllerError) as exc2:
            _ = ctl.bench.run([], str(audio))
        assert exc2.value.code == "EMPTY_MODELS"

        with pytest.raises(ControllerError) as exc3:
            _ = ctl.bench.run(["nonexistent.model"], str(audio))
        assert exc3.value.code == "UNKNOWN_MODEL"

        fq.is_running = True
        with pytest.raises(ControllerError) as exc4:
            _ = ctl.bench.run([MODEL_ID], str(audio))
        assert exc4.value.code == "QUEUE_BUSY"
        fq.is_running = False

        with pytest.raises(ControllerError) as exc5:
            _ = ctl.bench.run([MODEL_ID], str(audio), warmup=cast(Any, "yes"))
        assert exc5.value.code == "INVALID_SETTING"
    finally:
        ctl.close()


def test_bench_controller_run_history_cancel_and_mixer_ab(tmp_path: Path) -> None:
    ctl, _fq, fake_client, events = _make_controller(tmp_path)
    audio = tmp_path / "track.wav"
    audio.write_bytes(b"RIFFdata")

    created_runners: list[Any] = []
    release_event = threading.Event()

    class FakeRunner:
        def __init__(
            self,
            queue: Any,
            store: BenchmarkStore | None,
            *,
            input_file: Path,
            warmup: bool,
            on_status: Callable[[int, int, str, str], None] | None,
            work_dir: Path | None,
            keep_outputs: bool,
        ) -> None:
            _ = queue
            self.store: BenchmarkStore | None = store
            self.input_file: Path = input_file
            self.warmup: bool = warmup
            self.on_status: Callable[[int, int, str, str], None] | None = on_status
            self.work_dir: Path | None = work_dir
            self.keep_outputs: bool = keep_outputs
            self.cancelled: bool = False
            created_runners.append(self)

        def cancel(self) -> None:
            self.cancelled = True
            release_event.set()

        def run(self, tasks: list[BenchmarkTask]) -> list[BenchmarkOutcome]:
            outcomes: list[BenchmarkOutcome] = []
            for idx, task in enumerate(tasks):
                if self.on_status is not None:
                    self.on_status(idx, len(tasks), task.spec.name, "warmup" if self.warmup else "measure")
                    self.on_status(idx, len(tasks), task.spec.name, "measure")
                release_event.wait(timeout=2.0)
                rec = BenchmarkRecord(
                    preset_id="balanced",
                    device="cuda:0",
                    precision="fp16",
                    duration_sec=100.0,
                    segment_sec=8.0,
                    batch_size=1,
                    peak_vram_gb=4.2,
                    peak_vram_reserved_gb=4.4,
                    peak_ram_gb=1.8,
                    load_time_sec=1.5,
                    processing_time_sec=10.0,
                    model_id=task.spec.id,
                    gpu_name="Fake RTX",
                    created_at="2026-12-10T12:00:00Z",
                )
                if self.store is not None:
                    self.store.add(rec)
                manifest_path: str | None = None
                if self.keep_outputs and self.work_dir is not None:
                    mp = _write_manifest(self.work_dir / f"run_{idx}")
                    manifest_path = str(mp)
                outcomes.append(
                    BenchmarkOutcome(
                        model_id=task.spec.id,
                        model_name=task.spec.name,
                        record=rec,
                        error=None,
                        manifest_path=manifest_path,
                        input_file=str(self.input_file),
                    )
                )
            return outcomes

    bench = BenchController(
        settings_manager=ctl.settings_manager,
        model_manager=ctl.model_manager,
        queue_manager=ctl.queue_manager,
        benchmark_store=ctl.benchmark_store,
        mixer_controller=ctl.mixer,
        emit=lambda kind, payload: events.append((kind, payload)),
        runner_factory=FakeRunner,
    )
    try:
        # Run 1: keep_outputs=False -> no manifest -> open_outcome_in_mixer raises NO_MANIFEST.
        release_event.set()
        snap = bench.run([MODEL_ID], str(audio), warmup=False, keep_outputs=False)
        assert snap["running"] is True
        _wait_until(lambda: not bench.state()["running"])

        done = bench.state()
        assert len(done["outcomes"]) == 1
        assert done["outcomes"][0]["status"] == "ok"
        assert done["outcomes"][0]["rtf"] == 10.0
        assert done["outcomes"][0]["has_manifest"] is False
        assert len(done["history"]) == 1

        with pytest.raises(ControllerError) as exc_no_manifest:
            _ = bench.open_outcome_in_mixer(MODEL_ID)
        assert exc_no_manifest.value.code == "NO_MANIFEST"

        # Run 2: keep_outputs=True + cancel hook verification + A/B mixer launch + cleanup.
        release_event.clear()
        snap2 = bench.run([MODEL_ID], str(audio), warmup=True, keep_outputs=True)
        assert snap2["running"] is True
        work_dir = created_runners[-1].work_dir
        assert isinstance(work_dir, Path)
        _ = bench.cancel()
        assert created_runners[-1].cancelled is True
        _wait_until(lambda: not bench.state()["running"])

        done2 = bench.state()
        assert done2["outcomes"][0]["has_manifest"] is True
        mixer_snap = bench.open_outcome_in_mixer(MODEL_ID)
        assert mixer_snap["loading"] is True or mixer_snap["has_session"] is True
        _wait_until(lambda: ctl.mixer.state()["has_session"] and not ctl.mixer.state()["loading"])
        assert fake_client.last_request is not None

        # Clear history empties store & snapshot.
        cleared = bench.clear_history()
        assert cleared["history"] == []
        assert ctl.benchmark_store.records() == []
    finally:
        bench.close()
        ctl.close()

    assert not work_dir.exists()
    assert any(k == "bench" for k, _ in events)


def test_webapi_bench_envelopes_and_event_pump_coalescing(tmp_path: Path) -> None:
    ctl, _fq, _client, _events = _make_controller(tmp_path)
    api = WebApi(ctl)
    pump = EventPump(ctl)
    ctl.set_emitter(pump.emit)
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")

    try:
        st = api.bench_state()
        assert st["ok"] is True
        assert "available_models" in st["data"]
        assert "bench" in api.get_state()["data"]

        # Cancel picker -> {ok: True, data: None}
        with patch.object(api, "_dialog", return_value=[]):
            picked_cancel = api.bench_pick_input()
        assert picked_cancel == {"ok": True, "data": None}

        # Pick audio file -> updates input_file
        with patch.object(api, "_dialog", return_value=[str(audio)]):
            picked = api.bench_pick_input()
        assert picked["ok"] is True
        assert picked["data"]["input_file"] == str(audio)

        # Validation error envelope on empty model selection
        err = api.bench_run([], str(audio))
        assert err["ok"] is False
        assert err["error"]["code"] == "EMPTY_MODELS"

        # EventPump coalesces multiple "bench" payloads into one latest event
        pump.emit("bench", {"seq": 1})
        pump.emit("bench", {"seq": 2})
        batch = pump.drain()
        bench_events = [item for item in batch if item["kind"] == "bench"]
        assert len(bench_events) == 1
        assert bench_events[0]["payload"]["seq"] == 2

        cleared = api.bench_clear_history()
        assert cleared["ok"] is True
        assert cleared["data"]["history"] == []
    finally:
        ctl.close()
