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
        self.current_job: Job | None = None
        self.cancelled_current: int = 0

    def prioritize_job(self, job_id: str) -> None:
        job = next(j for j in self.jobs if j.id == job_id)
        self.jobs.remove(job)
        first = next((i for i, j in enumerate(self.jobs) if j.status == JobStatus.PENDING), len(self.jobs))
        self.jobs.insert(first, job)

    def cancel_current(self) -> None:
        self.cancelled_current += 1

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


def test_webview_available_and_hub_lifecycle_endpoints(tmp_path: Path, ctl: tuple[AppController, FakeQueue]) -> None:
    from app.models.contracts import ModelSource
    from app.models.manager import ModelMetadata
    from app.webui.app import webview_available

    assert isinstance(webview_available(), bool)
    controller, fq = ctl
    api = WebApi(controller)

    src_dir = tmp_path / "custom_src"
    src_dir.mkdir()
    weights = src_dir / "my_vr.ckpt"
    weights.write_bytes(b"not-a-valid-zip-checkpoint")
    cfg = src_dir / "my_vr.yaml"
    cfg.write_text("inference:\n  dim_t: 256\n", encoding="utf-8")

    try:
        with patch.object(api, "_dialog", return_value=[str(weights)]):
            picked = api.pick_weights_file()
        assert picked["ok"] is True
        assert picked["data"]["suggested_name"] == "my_vr"
        assert picked["data"]["config_path"] == str(cfg)

        # Invalid checkpoint is rejected with structured ControllerError envelope
        bad_imp = api.import_local_model("Bad VR", "vr", str(weights), str(cfg), "copy")
        assert bad_imp["ok"] is False

        # Valid local model registered in manager exercises verify, BUSY guard, remove, and cleanup envelopes
        base_spec = controller.model_manager.get_model_spec(MODEL_ID)
        assert base_spec is not None
        local_dict = base_spec.to_dict()
        local_dict["id"] = "local.test-vr-000011112222"
        local_dict["revision"] = "local-000011112222"
        local_dict["name"] = "Custom VR"
        local_dict["source"] = ModelSource.LOCAL.value
        local_spec = type(base_spec).from_dict(local_dict)

        with patch.object(controller.model_manager, "import_local_model", return_value=local_spec):
            controller.model_manager.specs[local_spec.id] = local_spec
            controller.model_manager.models[local_spec.id] = ModelMetadata(
                id=local_spec.id,
                name="Custom VR",
                category="Custom / Local",
                stems=["vocals"],
                checkpoint="my_vr.ckpt",
                installed=True,
                architecture=local_spec.architecture,
                backend_id=local_spec.backend_id,
                source=ModelSource.LOCAL.value,
            )
            imp = api.import_local_model("Custom VR", "vr", str(weights), str(cfg), "copy")
        assert imp["ok"] is True and imp["data"]["model_id"] == local_spec.id

        ver = controller.verify_model(local_spec.id)
        assert "message" in ver

        fq.jobs.append(Job(id="busy1", input_file="a.wav", output_dir="out", model_id=local_spec.id))
        busy_ver = api.verify_model(local_spec.id)
        assert busy_ver["ok"] is False and busy_ver["error"]["code"] == "BUSY"
        fq.jobs.clear()

        with patch.object(controller.model_manager, "remove_local_model", return_value=True):
            rem = api.remove_local_model(local_spec.id)
        assert rem["ok"] is True

        cleaned = api.cleanup_storage("all")
        assert cleaned["ok"] is True and cleaned["data"]["freed_mb"] == 0.0
    finally:
        controller.close()


# --- queue row actions, local model edit, background integrity check ---------------------------------


def _job(job_id: str, status: JobStatus, input_file: str = "in.wav") -> Job:
    job = Job(id=job_id, input_file=input_file, output_dir="out", model_id=MODEL_ID)
    job.status = status
    return job


def test_queue_row_actions(ctl: tuple[AppController, FakeQueue], tmp_path: Path) -> None:
    controller, fq = ctl
    src = _wav(tmp_path / "album" / "c.wav")
    running = _job("run", JobStatus.PROCESSING)
    fq.jobs = [running, _job("a", JobStatus.PENDING), _job("b", JobStatus.PENDING), _job("c", JobStatus.PENDING, src)]
    fq.current_job = running

    snap = controller.prioritize_job("c")
    assert [j["id"] for j in snap["jobs"]] == ["run", "c", "a", "b"]
    for bad in ("run", "missing"):
        with pytest.raises(ControllerError):
            _ = controller.prioritize_job(bad)

    _ = controller.cancel_job("run")
    assert fq.cancelled_current == 1
    with pytest.raises(ControllerError) as exc:
        _ = controller.cancel_job("a")
    assert exc.value.code == "INVALID_JOB_STATE"

    with patch.object(AppController, "open_path") as op:
        controller.open_job_input("c")
        controller.open_job_output("c")
    assert [c.args[0] for c in op.call_args_list] == [src, "out"]
    with pytest.raises(ControllerError) as exc:
        controller.open_job_input("a")  # in.wav does not exist
    assert exc.value.code == "NOT_FOUND"

    with patch("app.ui_core.controller.subprocess.run") as run, patch.object(AppController, "open_path"):
        controller.reveal_job_input("c")
    if run.called:  # Windows: Explorer with the file selected
        assert run.call_args.args[0] == ["explorer", f"/select,{Path(src)}"]

    api = WebApi(controller)
    assert api.prioritize_job("missing")["error"]["code"] == "UNKNOWN_JOB"


def _register_local(controller: AppController) -> str:
    from app.models.contracts import ModelSource
    from app.models.manager import ModelMetadata

    base = controller.model_manager.get_model_spec(MODEL_ID)
    assert base is not None
    raw = base.to_dict()
    raw.update(id="local.edit-000011112222", revision="local-000011112222", name="Old", source=ModelSource.LOCAL.value)
    spec = type(base).from_dict(raw)
    controller.model_manager.specs[spec.id] = spec
    controller.model_manager.models[spec.id] = ModelMetadata(
        id=spec.id,
        name="Old",
        category="Custom / Local",
        stems=["vocals"],
        checkpoint="x.ckpt",
        installed=True,
        architecture=spec.architecture,
        backend_id=spec.backend_id,
        source=ModelSource.LOCAL.value,
    )
    return spec.id


def test_update_local_model(ctl: tuple[AppController, FakeQueue]) -> None:
    controller, _ = ctl
    mid = _register_local(controller)
    with patch.object(controller.model_manager, "update_local_model_details", return_value=True) as upd:
        res = controller.update_local_model(mid, "  New   name ", " notes ")
    assert upd.call_args.kwargs == {"display_name": "New name", "description": "notes"}
    assert res["model_id"] == mid and "models" in res["catalog"]
    with pytest.raises(ControllerError) as exc:
        _ = controller.update_local_model(mid, "   ", "")
    assert exc.value.code == "INVALID_NAME"
    with patch.object(controller.model_manager, "update_local_model_details", return_value=False):
        assert WebApi(controller).update_local_model(MODEL_ID, "X", "")["error"]["code"] == "INVALID_TARGET"


def test_background_verify_progress_cancel_and_redownload(ctl: tuple[AppController, FakeQueue]) -> None:
    import threading

    from app.inference.artifacts import ArtifactError, IntegrityReport, IntegrityStatus

    controller, fq = ctl
    events: list[tuple[str, dict[str, Any]]] = []
    done = threading.Event()

    def _emit(kind: str, payload: dict[str, Any]) -> None:
        events.append((kind, payload))
        if kind == "verify" and payload["kind"] == "done":
            done.set()

    controller.set_emitter(_emit)
    gate = threading.Event()
    report = IntegrityReport(status=IntegrityStatus.CORRUPTED, location="managed", checks=())

    def _fake_verify(_mid: str, *, progress_cb: Any = None, cancel_event: Any = None) -> IntegrityReport:
        progress_cb("verifying", 0.5, "50%")
        assert gate.wait(5)
        if cancel_event.is_set():
            raise ArtifactError("VERIFY_CANCELLED", "cancelled", recoverable=True)
        progress_cb("verifying", 1.0, "100%")
        return report

    with patch.object(controller.model_manager, "verify_model_integrity", side_effect=_fake_verify):
        api = WebApi(controller)
        started = api.verify_model(MODEL_ID)
        assert started == {"ok": True, "data": {"model_id": MODEL_ID}}
        assert controller.verify_status() == {"model_id": MODEL_ID}
        assert api.verify_model(MODEL_ID)["error"]["code"] == "BUSY"  # one check at a time
        gate.set()
        assert done.wait(5)
        verify_events = [p for k, p in events if k == "verify"]
        assert [p["kind"] for p in verify_events] == ["started", "progress", "progress", "done"]
        result = verify_events[-1]["result"]
        assert result["damaged"] is True and result["can_redownload"] is True
        assert controller.verify_status() == {"model_id": None}

        # cancel path
        events.clear()
        done.clear()
        gate.clear()
        _ = controller.start_verify(MODEL_ID)
        controller.cancel_verify()
        gate.set()
        assert done.wait(5)
        last = [p for k, p in events if k == "verify"][-1]
        assert last.get("cancelled") is True and "result" not in last

    # busy model cannot be verified
    fq.jobs = [_job("p", JobStatus.PENDING)]
    with pytest.raises(ControllerError) as exc:
        _ = controller.start_verify(MODEL_ID)
    assert exc.value.code == "BUSY"
    with pytest.raises(ControllerError):
        _ = controller.redownload_model(MODEL_ID)
    fq.jobs = []

    with (
        patch.object(controller.model_manager, "delete_model_cache", return_value=0) as dele,
        patch.object(controller.downloads, "enqueue", return_value=[MODEL_ID]) as enq,
    ):
        res = controller.redownload_model(MODEL_ID)
    assert dele.called and enq.call_args.args[0] == [MODEL_ID] and res["model_id"] == MODEL_ID
    controller.settings.offline_mode = True
    with pytest.raises(ControllerError) as exc:
        _ = controller.redownload_model(MODEL_ID)
    assert exc.value.code == "OFFLINE"
    controller.close()
