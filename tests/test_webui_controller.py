"""WebView2 UI backend: AppController (toolkit-free), bridge envelope, event pump coalescing, --ui flag."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest

from app.inference.artifacts import ArtifactStore
from app.inference.job import Job, JobStatus
from app.inference.protocol import AudioExportFormat
from app.inference.queue_manager import QueueManager
from app.main import _requested_ui  # pyright: ignore[reportPrivateUsage]
from app.models.local_store import LocalModelStore
from app.models.manager import ModelManager
from app.storage.settings import SettingsManager
from app.ui_core.controller import AppController, ControllerError
from app.webui.bridge import EventPump, WebApi

MODEL_ID = "demucs.htdemucs"


class FakeQueue:
    """Duck-typed QueueManager: records enqueue calls instead of preparing jobs."""

    def __init__(self) -> None:
        self.on_job_updated: Any = None
        self.jobs: list[Job] = []
        self.is_running: bool = False
        self.enqueued: list[dict[str, Any]] = []
        self.started: int = 0
        self.settings: Any = None
        self.device: str = "auto"

    def has_pending_preparations(self) -> bool:
        return False

    def tracked_input_files(self) -> set[str]:
        return {j.input_file for j in self.jobs} | {str(e["input_file"]) for e in self.enqueued}

    def enqueue_async(self, **kwargs: Any) -> None:
        self.enqueued.append(kwargs)
        self.jobs.append(
            Job(
                id=f"j{len(self.jobs)}",
                input_file=str(kwargs["input_file"]),
                output_dir=str(kwargs["base_output_dir"]),
                model_id=kwargs["model_spec"].id,
            )
        )

    def start_processing(self) -> None:
        self.started += 1
        self.is_running = True

    def cancel_all(self) -> None:
        self.is_running = False

    def clear_jobs(self) -> None:
        self.jobs.clear()

    def clear_finished_jobs(self) -> None:
        self.jobs = [
            j for j in self.jobs if j.status not in (JobStatus.FINISHED, JobStatus.FAILED, JobStatus.CANCELLED)
        ]

    def remove_job(self, job_id: str) -> None:
        self.jobs = [j for j in self.jobs if j.id != job_id]

    def process_ui_events(self) -> None:
        return None

    def stop(self) -> None:
        return None


@pytest.fixture
def ctl(tmp_path: Path) -> tuple[AppController, FakeQueue]:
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
    controller = AppController(
        settings_manager=sm, model_manager=mm, queue_manager=cast(QueueManager, cast(object, fq))
    )
    sm.settings.selected_model = MODEL_ID
    sm.settings.input_folder = ""
    sm.settings.output_folder = ""
    return controller, fq


def _wav(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(b"RIFF0000WAVE")
    return str(path)


def test_state_is_json_serializable(ctl: tuple[AppController, FakeQueue]) -> None:
    controller, _ = ctl
    state = controller.get_state()
    _ = json.dumps(state)
    _ = json.dumps(controller.translations(), ensure_ascii=False)
    assert state["model"]["id"] == MODEL_ID
    assert {p["id"] for p in state["model"]["presets"]} == {"fast", "balanced", "quality"}
    assert "shifts" in {p["key"] for p in state["model"]["params"]}


def test_update_settings_validates_and_clamps(ctl: tuple[AppController, FakeQueue]) -> None:
    controller, fq = ctl
    state = controller.update_settings(
        {"overlap": 99, "tta": True, "export_format": AudioExportFormat.FLAC.value, "device": "cpu"}
    )
    assert state["settings"]["overlap"] == 16
    assert state["settings"]["tta"] is True
    assert fq.device == "cpu"
    assert controller.settings_manager.settings_file.exists()
    for bad in ({"device": "tpu"}, {"tta": "yes"}, {"nope": 1}, {"overlap": True}):
        with pytest.raises(ControllerError):
            _ = controller.update_settings(bad)


def test_params_presets_and_export(ctl: tuple[AppController, FakeQueue]) -> None:
    controller, _ = ctl
    state = controller.set_param("shifts", "3")
    shifts = next(p for p in state["model"]["params"] if p["key"] == "shifts")
    assert shifts["value"] == 3
    with pytest.raises(ControllerError) as exc:
        _ = controller.set_param("shifts", "abc")
    assert exc.value.code == "INVALID_PARAM"
    with pytest.raises(ControllerError):
        _ = controller.set_param("tta", "1")  # common controls go through update_settings
    state = controller.reset_params()
    assert controller.settings.arch_overrides.get("htdemucs") is None

    _ = controller.apply_preset("fast")
    assert controller.get_state()["model"]["active_preset"] == "fast"
    with pytest.raises(ControllerError):
        _ = controller.apply_preset("missing")

    state = controller.set_export(["vocals", "drums", "bogus"], [])
    assert state["model"]["export_stems"] == ["drums", "vocals"]
    with pytest.raises(ControllerError) as exc:
        _ = controller.set_export([], [])
    assert exc.value.code == "EMPTY_EXPORT"
    _ = controller.set_export(["drums", "bass", "other", "vocals"], [])
    assert MODEL_ID not in controller.settings.export_stems_by_model


def test_add_paths_dedups_and_skips_output_dir(ctl: tuple[AppController, FakeQueue], tmp_path: Path) -> None:
    controller, fq = ctl
    album = tmp_path / "album"
    a = _wav(album / "a.wav")
    _ = _wav(album / "b.flac")
    _ = (album / "notes.txt").write_text("x")
    _ = _wav(album / "separated" / "old_vocals.wav")
    _ = controller.update_settings({"input_folder": str(album), "output_folder": str(album / "separated")})

    res = controller.add_paths([str(album)])
    assert res["added"] == 2
    assert {Path(e["input_file"]).name for e in fq.enqueued} == {"a.wav", "b.flac"}
    first = fq.enqueued[0]
    assert first["base_output_dir"] == str(album / "separated")
    assert first["model_spec"].id == MODEL_ID
    assert first["export_policy"].format == AudioExportFormat(controller.settings.export_format)

    assert controller.add_paths([a])["added"] == 0  # already tracked


def test_start_requires_pending_jobs(ctl: tuple[AppController, FakeQueue], tmp_path: Path) -> None:
    controller, fq = ctl
    with pytest.raises(ControllerError) as exc:
        _ = controller.start()
    assert exc.value.code == "EMPTY_QUEUE"
    _ = controller.add_paths([_wav(tmp_path / "x.wav")])
    snap = controller.start()
    assert fq.started == 1 and snap["running"] is True
    assert controller.stop()["running"] is False


def test_select_unknown_model_and_missing_model(ctl: tuple[AppController, FakeQueue]) -> None:
    controller, _ = ctl
    with pytest.raises(ControllerError):
        _ = controller.select_model("does.not.exist")
    controller.settings.selected_model = ""
    assert controller.get_state()["model"] is None
    with pytest.raises(ControllerError) as exc:
        _ = controller.add_paths([])
    assert exc.value.code == "NO_MODEL"


def test_web_api_envelope(ctl: tuple[AppController, FakeQueue]) -> None:
    controller, _ = ctl
    api = WebApi(controller)
    ok = api.update_settings({"tta": False})
    assert ok["ok"] is True and "settings" in ok["data"]
    bad = api.update_settings({"device": "tpu"})
    assert bad == {"ok": False, "error": {"code": "INVALID_SETTING", "message": bad["error"]["message"]}}
    with patch.object(controller, "get_state", side_effect=RuntimeError("boom")):
        crash = api.get_state()
    assert crash["ok"] is False and crash["error"]["code"] == "INTERNAL_ERROR"
    assert not any(name.startswith("_controller") for name in dir(api) if not name.startswith("_"))


def test_event_pump_coalesces_job_updates(ctl: tuple[AppController, FakeQueue]) -> None:
    controller, _ = ctl
    pump = EventPump(controller)
    for pct in (0.1, 0.5, 0.9):
        pump.emit("job", {"job": {"id": "j1", "progress": pct}, "queue": {"n": pct}})
    pump.emit("boot", {"message": "x"})
    pump.emit("download", {"kind": "progress"})
    batch = pump.drain()
    kinds = [e["kind"] for e in batch]
    assert kinds == ["boot", "download", "job", "queue"]
    assert batch[2]["payload"]["progress"] == 0.9
    assert pump.drain() == []

    sent: list[str] = []

    class _Win:
        def evaluate_js(self, script: str, callback: Any = None) -> None:
            sent.append(script)

    pump.attach(_Win())
    pump.emit("error", {"message": "Ünïcode </script>"})
    pump.flush()
    assert len(sent) == 1 and sent[0].startswith("window.__bsrEvents && window.__bsrEvents([")


def test_requested_ui_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BSR_UI", raising=False)
    assert _requested_ui([]) == "tk"
    assert _requested_ui(["--ui=web"]) == "web"
    assert _requested_ui(["--ui", "WEB"]) == "web"
    assert _requested_ui(["--ui=qt"]) == "tk"
    monkeypatch.setenv("BSR_UI", "web")
    assert _requested_ui([]) == "web"
