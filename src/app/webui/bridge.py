"""Python <-> JS bridge for the WebView2 UI.

``WebApi`` public methods are exposed to JS as ``window.pywebview.api.<name>(...)``; each returns
``{"ok": true, "data": ...}`` or ``{"ok": false, "error": {"code", "message"}}`` so the frontend never sees
raw tracebacks. Private attributes (leading underscore) are not exposed by pywebview.

``EventPump`` drives queue callbacks off the UI thread and pushes coalesced events to the page.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, cast, final

from app.audio.scanner import SUPPORTED_EXTENSIONS
from app.core.logging import get_logger
from app.ui_core.controller import AppController, ControllerError

logger = get_logger(__name__)


class JsWindow(Protocol):
    def evaluate_js(self, script: str, callback: Callable[..., Any] | None = None) -> Any: ...


def _ok(data: object = None) -> dict[str, Any]:
    return {"ok": True, "data": data}


def _err(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message}}


def _call(fn: Callable[[], object]) -> dict[str, Any]:
    try:
        return _ok(fn())
    except ControllerError as exc:
        return _err(exc.code, exc.message)
    except Exception as exc:
        logger.exception("Web API call failed")
        return _err("INTERNAL_ERROR", str(exc) or exc.__class__.__name__)


@final
class EventPump:
    """Coalesces events (latest job state per id, latest queue/download snapshot) and flushes them in batches."""

    def __init__(self, controller: AppController, interval_sec: float = 0.08) -> None:
        self._controller: AppController = controller
        self._interval: float = interval_sec
        self._lock: threading.Lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._jobs: dict[str, dict[str, Any]] = {}
        self._latest: dict[str, dict[str, Any]] = {}
        self._window: JsWindow | None = None
        self._stop: threading.Event = threading.Event()
        self._thread: threading.Thread | None = None

    def attach(self, window: JsWindow) -> None:
        self._window = window

    def emit(self, kind: str, payload: dict[str, Any]) -> None:
        with self._lock:
            if kind == "job":
                job = payload.get("job")
                if isinstance(job, dict):
                    job_d = cast(dict[str, Any], job)
                    self._jobs[str(job_d.get("id"))] = job_d
                queue = payload.get("queue")
                if isinstance(queue, dict):
                    self._latest["queue"] = cast(dict[str, Any], queue)
            elif kind in ("state", "queue", "mixer", "lab", "bench"):
                self._latest[kind] = payload
            else:
                self._events.append({"kind": kind, "payload": payload})

    def drain(self) -> list[dict[str, Any]]:
        with self._lock:
            batch = list(self._events)
            batch.extend({"kind": "job", "payload": j} for j in self._jobs.values())
            batch.extend({"kind": k, "payload": v} for k, v in self._latest.items())
            self._events.clear()
            self._jobs.clear()
            self._latest.clear()
        return batch

    def flush(self) -> None:
        window = self._window
        if window is None:
            return
        batch = self.drain()
        if not batch:
            return
        payload = json.dumps(batch, ensure_ascii=False, default=str)
        try:
            _ = window.evaluate_js(f"window.__bsrEvents && window.__bsrEvents({payload})")
        except Exception:
            logger.debug("Event flush failed", exc_info=True)

    def start(self) -> None:
        def _run() -> None:
            while not self._stop.is_set():
                try:
                    self._controller.pump()
                except Exception:
                    logger.debug("Controller pump failed", exc_info=True)
                self.flush()
                time.sleep(self._interval)

        self._thread = threading.Thread(target=_run, name="webui-event-pump", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


def bind_window(api: WebApi, window: Any) -> None:
    """Gives the API access to native dialogs (kept off the exposed surface)."""
    api._window = window  # pyright: ignore[reportPrivateUsage]


@final
class WebApi:
    def __init__(self, controller: AppController) -> None:
        self._controller: AppController = controller
        self._window: Any = None

    # --- state -----------------------------------------------------------------------------------

    def get_state(self) -> dict[str, Any]:
        return _call(self._controller.get_state)

    def get_translations(self) -> dict[str, Any]:
        return _call(self._controller.translations)

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        return _call(lambda: self._controller.update_settings(patch))

    # --- model / params --------------------------------------------------------------------------

    def select_model(self, model_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.select_model(model_id))

    def apply_preset(self, preset_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.apply_preset(preset_id))

    def set_param(self, key: str, value: Any) -> dict[str, Any]:
        return _call(lambda: self._controller.set_param(key, value))

    def reset_params(self) -> dict[str, Any]:
        return _call(self._controller.reset_params)

    def set_export(self, stems: list[str], derived: list[str]) -> dict[str, Any]:
        return _call(lambda: self._controller.set_export(list(stems), list(derived)))

    def list_models(self) -> dict[str, Any]:
        return _call(self._controller.list_models)

    def toggle_favorite(self, model_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.toggle_favorite(model_id))

    def download_models(self, model_ids: list[str]) -> dict[str, Any]:
        return _call(lambda: self._controller.download_models(list(model_ids)))

    def cancel_download(self, model_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.cancel_download(model_id))

    def verify_model(self, model_id: str) -> dict[str, Any]:
        """Starts a background integrity check; results arrive as ``verify`` events."""
        return _call(lambda: self._controller.start_verify(model_id))

    def cancel_verify(self) -> dict[str, Any]:
        return _call(self._controller.cancel_verify)

    def verify_status(self) -> dict[str, Any]:
        return _call(self._controller.verify_status)

    def redownload_model(self, model_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.redownload_model(model_id))

    def update_local_model(self, model_id: str, name: str, description: str) -> dict[str, Any]:
        return _call(lambda: self._controller.update_local_model(model_id, name, description))

    def delete_model_cache(self, model_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.delete_model_cache(model_id))

    def pick_weights_file(self) -> dict[str, Any]:
        def _run() -> object:
            picks = self._dialog("weights", multiple=False)
            return self._controller.autofill_local_config(picks[0]) if picks else None

        return _call(_run)

    def pick_config_file(self) -> dict[str, Any]:
        def _run() -> object:
            picks = self._dialog("config", multiple=False)
            return {"config_path": picks[0]} if picks else None

        return _call(_run)

    def match_local_config(self, architecture: str, weights_path: str) -> dict[str, Any]:
        return _call(lambda: self._controller.match_pymss_config(architecture, weights_path))

    def import_local_model(
        self,
        name: str,
        architecture: str,
        weights_path: str,
        config_path: str | None = None,
        storage_policy: str = "copy",
    ) -> dict[str, Any]:
        return _call(
            lambda: self._controller.import_local_model(
                name=name,
                architecture=architecture,
                weights_path=weights_path,
                config_path=config_path,
                storage_policy=storage_policy,
            )
        )

    def remove_local_model(self, model_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.remove_local_model(model_id))

    def cleanup_storage(self, mode: str = "all") -> dict[str, Any]:
        return _call(lambda: self._controller.cleanup_storage(mode))

    def open_app_data(self) -> dict[str, Any]:
        return _call(self._controller.open_app_data_dir)

    # --- queue -----------------------------------------------------------------------------------

    def add_paths(self, paths: list[str]) -> dict[str, Any]:
        return _call(lambda: self._controller.add_paths(list(paths)))

    def start(self) -> dict[str, Any]:
        return _call(self._controller.start)

    def stop(self) -> dict[str, Any]:
        return _call(self._controller.stop)

    def clear_finished(self) -> dict[str, Any]:
        return _call(self._controller.clear_finished)

    def clear_all(self) -> dict[str, Any]:
        return _call(self._controller.clear_all)

    def remove_job(self, job_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.remove_job(job_id))

    def prioritize_job(self, job_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.prioritize_job(job_id))

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.cancel_job(job_id))

    def open_job_input(self, job_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.open_job_input(job_id))

    def reveal_job_input(self, job_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.reveal_job_input(job_id))

    def open_job_output(self, job_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.open_job_output(job_id))

    def open_path(self, path: str) -> dict[str, Any]:
        return _call(lambda: self._controller.open_path(path))

    # --- mixer -----------------------------------------------------------------------------------

    def mixer_state(self) -> dict[str, Any]:
        return _call(self._controller.mixer.state)

    def mixer_open_job(self, job_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.mixer.open_job(job_id))

    def mixer_open_manifest(self, manifest_path: str | None = None) -> dict[str, Any]:
        def _run() -> object:
            chosen = manifest_path
            if not chosen:
                picks = self._dialog(
                    "manifest",
                    initial_dir=str(self._controller.mixer.state().get("default_save_dir") or ""),
                )
                if not picks:
                    return None
                chosen = picks[0]
            return self._controller.mixer.open_manifest(chosen)

        return _call(_run)

    def mixer_play(self) -> dict[str, Any]:
        return _call(self._controller.mixer.play)

    def mixer_pause(self) -> dict[str, Any]:
        return _call(self._controller.mixer.pause)

    def mixer_stop(self) -> dict[str, Any]:
        return _call(self._controller.mixer.stop)

    def mixer_seek(self, sec: float) -> dict[str, Any]:
        return _call(lambda: self._controller.mixer.seek(sec))

    def mixer_set_track(
        self,
        track_id: str,
        gain: float | None = None,
        mute: bool | None = None,
        solo: bool | None = None,
    ) -> dict[str, Any]:
        return _call(lambda: self._controller.mixer.set_track(track_id, gain=gain, mute=mute, solo=solo))

    def mixer_set_master(self, gain: float) -> dict[str, Any]:
        return _call(lambda: self._controller.mixer.set_master(gain))

    def mixer_set_ab(self, mode: str) -> dict[str, Any]:
        return _call(lambda: self._controller.mixer.set_ab(mode))

    def mixer_set_level_match(self, enabled: bool) -> dict[str, Any]:
        return _call(lambda: self._controller.mixer.set_level_match(enabled))

    def mixer_set_loop(self, enabled: bool, start: float | None = None, end: float | None = None) -> dict[str, Any]:
        return _call(lambda: self._controller.mixer.set_loop(enabled, start_sec=start, end_sec=end))

    def mixer_export(self, fmt: str | None = None, output_path: str | None = None) -> dict[str, Any]:
        def _run() -> object:
            target = output_path
            if not target:
                st = self._controller.mixer.state()
                raw_title = str(st.get("title") or "mix")
                stem = Path(raw_title).stem or "mix"
                ext = ".flac" if fmt == "FLAC" else ".mp3" if fmt == "MP3 320kbps" else ".wav"
                picks = self._save_mix_dialog(
                    initial_dir=str(st.get("default_save_dir") or self._controller.effective_output_dir()),
                    filename=f"{stem}__custom_mix{ext}",
                )
                if not picks:
                    return None
                target = picks[0]
            return self._controller.mixer.export_mix(target, fmt=fmt)

        return _call(_run)

    # --- lab -------------------------------------------------------------------------------------

    def lab_state(self) -> dict[str, Any]:
        return _call(self._controller.lab.state)

    def lab_pick_and_analyze(self) -> dict[str, Any]:
        def _run() -> object:
            picks = self._dialog("files", multiple=False)
            if not picks:
                return None
            return self._controller.lab.analyze(picks[0])

        return _call(_run)

    def lab_analyze(self, path: str, force: bool = False) -> dict[str, Any]:
        return _call(lambda: self._controller.lab.analyze(path, force=bool(force)))

    def lab_analyze_job(self, job_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.lab.analyze_job(job_id))

    def lab_list_chains(self) -> dict[str, Any]:
        return _call(self._controller.lab.list_chains)

    def lab_save_chain(self, spec: dict[str, Any]) -> dict[str, Any]:
        return _call(lambda: self._controller.lab.save_chain(spec))

    def lab_delete_chain(self, chain_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.lab.delete_chain(chain_id))

    def lab_validate_chain(self, spec: dict[str, Any]) -> dict[str, Any]:
        return _call(lambda: self._controller.lab.validate_chain(spec))

    def lab_update_settings(
        self, batch_by_stage: bool | None = None, keep_intermediate: bool | None = None
    ) -> dict[str, Any]:
        return _call(
            lambda: self._controller.lab.update_settings(
                batch_by_stage=batch_by_stage, keep_intermediate=keep_intermediate
            )
        )

    def lab_run_quick_dsp(
        self, path: str, steps: list[dict[str, Any]], open_in_mixer: bool = True
    ) -> dict[str, Any]:
        return _call(lambda: self._controller.lab.run_quick_dsp(path, list(steps), open_in_mixer=bool(open_in_mixer)))

    def lab_run_chain(
        self,
        chain_or_id: str | dict[str, Any],
        files: list[str] | None = None,
        batch_by_stage: bool | None = None,
        keep_intermediate: bool | None = None,
    ) -> dict[str, Any]:
        def _run() -> object:
            chosen = list(files) if files else self._dialog("files", multiple=True)
            if not chosen:
                return None
            return self._controller.lab.run_chain(
                chain_or_id,
                chosen,
                batch_by_stage=batch_by_stage,
                keep_intermediate=keep_intermediate,
            )

        return _call(_run)

    def lab_pick_folder_and_run_chain(
        self,
        chain_or_id: str | dict[str, Any],
        batch_by_stage: bool | None = None,
        keep_intermediate: bool | None = None,
    ) -> dict[str, Any]:
        def _run() -> object:
            folders = self._dialog("folder")
            if not folders:
                return None
            return self._controller.lab.run_chain(
                chain_or_id,
                folders,
                batch_by_stage=batch_by_stage,
                keep_intermediate=keep_intermediate,
            )

        return _call(_run)

    def lab_cancel(self) -> dict[str, Any]:
        return _call(self._controller.lab.cancel)

    def lab_open_result_in_mixer(self, track_index: int = -1) -> dict[str, Any]:
        return _call(lambda: self._controller.lab.open_result_in_mixer(int(track_index)))

    # --- mastering -------------------------------------------------------------------------------

    def lab_dsp_schema(self) -> dict[str, Any]:
        return _call(self._controller.lab.dsp_schema)

    def lab_suggest_mastering(self, profile_id: str = "streaming", allow_ai: bool = True) -> dict[str, Any]:
        return _call(lambda: self._controller.lab.suggest_mastering(str(profile_id), allow_ai=bool(allow_ai)))

    def lab_check_delivery(self, export_format: str, ceiling_dbtp: float) -> dict[str, Any]:
        return _call(lambda: self._controller.lab.check_delivery(str(export_format), float(ceiling_dbtp)))

    def lab_pick_reference(self) -> dict[str, Any]:
        def _run() -> object:
            picks = self._dialog("files", multiple=False)
            return {"path": picks[0]} if picks else None

        return _call(_run)

    def lab_pick_plugin(self) -> dict[str, Any]:
        def _run() -> object:
            picks = self._dialog("vst3", multiple=False)
            return {"path": picks[0]} if picks else None

        return _call(_run)

    def lab_stem_master_job(self, job_id: str, profile_id: str = "streaming") -> dict[str, Any]:
        return _call(lambda: self._controller.lab.stem_master_job(str(job_id), str(profile_id)))

    def lab_cancel_master(self) -> dict[str, Any]:
        return _call(self._controller.lab.cancel_master)

    def mixer_send_to_lab(self) -> dict[str, Any]:
        return _call(self._controller.lab.send_mix_to_lab)

    # --- add-ons ---------------------------------------------------------------------------------

    def addons_list(self) -> dict[str, Any]:
        return _call(self._controller.list_addons)

    def addons_install(self, addon_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.install_addon(addon_id))

    def addons_cancel(self) -> dict[str, Any]:
        return _call(self._controller.cancel_addon_install)

    def addons_uninstall(self, addon_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.uninstall_addon(addon_id))

    # --- bench -----------------------------------------------------------------------------------

    def bench_state(self) -> dict[str, Any]:
        return _call(self._controller.bench.state)

    def bench_pick_input(self) -> dict[str, Any]:
        def _run() -> object:
            picks = self._dialog("files", multiple=False)
            if not picks:
                return None
            return self._controller.bench.set_input_file(picks[0])

        return _call(_run)

    def bench_set_input(self, path: str) -> dict[str, Any]:
        return _call(lambda: self._controller.bench.set_input_file(path))

    def bench_run(
        self,
        model_ids: list[str],
        input_file: str | None = None,
        warmup: bool = True,
        keep_outputs: bool = False,
    ) -> dict[str, Any]:
        def _run() -> object:
            chosen = input_file
            if chosen is None and not str(self._controller.bench.state().get("input_file") or "").strip():
                picks = self._dialog("files", multiple=False)
                if not picks:
                    return None
                chosen = picks[0]
            return self._controller.bench.run(
                list(model_ids),
                chosen,
                warmup=bool(warmup),
                keep_outputs=bool(keep_outputs),
            )

        return _call(_run)

    def bench_cancel(self) -> dict[str, Any]:
        return _call(self._controller.bench.cancel)

    def bench_open_in_mixer(self, model_id: str) -> dict[str, Any]:
        return _call(lambda: self._controller.bench.open_outcome_in_mixer(model_id))

    def bench_clear_history(self) -> dict[str, Any]:
        return _call(self._controller.bench.clear_history)

    # --- native dialogs --------------------------------------------------------------------------

    def _dialog(self, kind: str, *, multiple: bool = False, initial_dir: str = "") -> list[str]:
        import webview

        if self._window is None:
            return []
        exts = ";".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
        kwargs: dict[str, Any] = {}
        if initial_dir and Path(initial_dir).is_dir():
            kwargs["directory"] = initial_dir
        if kind == "folder":
            res = self._window.create_file_dialog(webview.FileDialog.FOLDER, **kwargs)
        elif kind == "manifest":
            res = self._window.create_file_dialog(
                webview.FileDialog.OPEN,
                allow_multiple=False,
                file_types=("Separation Manifest (manifest.json;*.json)", "All files (*.*)"),
                **kwargs,
            )
        elif kind == "weights":
            res = self._window.create_file_dialog(
                webview.FileDialog.OPEN,
                allow_multiple=False,
                file_types=("Checkpoints (*.safetensors;*.ckpt;*.pth;*.pt;*.th)", "All files (*.*)"),
                **kwargs,
            )
        elif kind == "vst3":
            res = self._window.create_file_dialog(
                webview.FileDialog.OPEN,
                allow_multiple=False,
                file_types=("VST3 plugins (*.vst3)", "All files (*.*)"),
                **kwargs,
            )
        elif kind == "config":
            res = self._window.create_file_dialog(
                webview.FileDialog.OPEN,
                allow_multiple=False,
                file_types=("YAML/JSON Config (*.yaml;*.yml;*.json)", "All files (*.*)"),
                **kwargs,
            )
        else:
            res = self._window.create_file_dialog(
                webview.FileDialog.OPEN,
                allow_multiple=multiple,
                file_types=(f"Audio files ({exts})", "All files (*.*)"),
                **kwargs,
            )
        if not res:
            return []
        return [str(x) for x in (res if isinstance(res, (list, tuple)) else [res])]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]

    def _save_mix_dialog(self, *, initial_dir: str = "", filename: str = "mix.wav") -> list[str]:
        import webview

        if self._window is None:
            return []
        kwargs: dict[str, Any] = {
            "save_filename": filename,
            "file_types": ("WAV 24-bit (*.wav)", "FLAC (*.flac)", "MP3 320kbps (*.mp3)", "All files (*.*)"),
        }
        if initial_dir and Path(initial_dir).is_dir():
            kwargs["directory"] = initial_dir
        res = self._window.create_file_dialog(webview.FileDialog.SAVE, **kwargs)
        if not res:
            return []
        return [str(x) for x in (res if isinstance(res, (list, tuple)) else [res])]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]

    def pick_files(self) -> dict[str, Any]:
        def _run() -> object:
            files = self._dialog("files", multiple=True)
            return self._controller.add_paths(files) if files else {"added": 0, "found": 0}

        return _call(_run)

    def pick_input_folder(self) -> dict[str, Any]:
        def _run() -> object:
            folders = self._dialog("folder")
            return self._controller.set_input_folder(folders[0]) if folders else None

        return _call(_run)

    def pick_output_folder(self) -> dict[str, Any]:
        def _run() -> object:
            folders = self._dialog("folder")
            return self._controller.update_settings({"output_folder": folders[0]}) if folders else None

        return _call(_run)
