"""Toolkit-independent Audio Preview & Stem Mixer controller for WebView2 UI."""

from __future__ import annotations

import contextlib
import math
import queue
import threading
import time
from pathlib import Path
from typing import Any, final

from app.audio_engine.client import AudioPlayerClient
from app.audio_engine.contracts import (
    MAX_TRACK_GAIN,
    MIN_LOOP_SPAN_SEC,
    MIN_TRACK_GAIN,
    AbMode,
    MixerLoadedInfo,
    MixerSessionRequest,
    PlayerTelemetry,
    build_session_from_job,
    build_session_from_manifest,
    infer_export_format_from_path,
)
from app.core.logging import get_logger
from app.core.validation import ContractValidationError
from app.inference.job import JobStatus
from app.inference.protocol import AudioExportFormat
from app.inference.queue_manager import QueueManager
from app.models.manager import ModelManager
from app.storage.settings import SettingsManager
from app.ui_core.errors import ControllerError, Emit

logger = get_logger(__name__)


def _require_finite_float(val: object, code: str, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ControllerError(code, f"{name} must be a number")
    out = float(val)
    if not math.isfinite(out):
        raise ControllerError(code, f"{name} must be finite")
    return out


@final
class MixerController:
    """Thread-safe controller owning AudioPlayerClient session state and throttled telemetry."""

    def __init__(
        self,
        *,
        settings_manager: SettingsManager,
        model_manager: ModelManager,
        queue_manager: QueueManager,
        client: AudioPlayerClient | None = None,
        emit: Emit | None = None,
        telemetry_hz: float = 25.0,
    ) -> None:
        self._lock: threading.RLock = threading.RLock()
        self.settings_manager: SettingsManager = settings_manager
        self.settings = settings_manager.settings
        self.model_manager: ModelManager = model_manager
        self.queue_manager: QueueManager = queue_manager
        self.client: AudioPlayerClient = client if client is not None else AudioPlayerClient()
        self._emit_fn: Emit | None = emit

        hz = max(10.0, min(60.0, float(telemetry_hz)))
        self._telemetry_interval_sec: float = 1.0 / hz
        self._last_tel_emit: float = 0.0
        self._last_emitted_sig: tuple[bool, AbMode, bool] | None = None

        self._closing: bool = False
        self._loading: bool = False
        self._exporting: bool = False
        self._load_error: str = ""
        self._load_seq: int = 0

        self._active_title: str = ""
        self._active_model: str = ""
        self._default_save_dir: str = ""
        self._sample_rate: int = 44100
        self._duration_sec: float = 0.0
        self._position_sec: float = 0.0
        self._playing: bool = False
        self._ab_mode: AbMode = "mix"
        self._level_match: bool = bool(self.settings.preview_level_match)
        self._master_gain: float = max(0.0, min(1.0, float(self.settings.preview_master_volume)))
        self._loop_enabled: bool = False
        self._loop_start_sec: float | None = None
        self._loop_end_sec: float | None = None
        self._attenuation_factor: float = 1.0
        self._clipped: bool = False
        self._master_peak_l: float = 0.0
        self._master_peak_r: float = 0.0
        self._waveform_peaks: tuple[float, ...] = ()
        self._has_original: bool = False
        self._tracks: dict[str, dict[str, Any]] = {}
        self._track_order: list[str] = []
        self._track_peaks: dict[str, float] = {}
        self._warnings: list[str] = []

    def set_emitter(self, emit: Emit | None) -> None:
        self._emit_fn = emit

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        fn = self._emit_fn
        if fn is None:
            return
        try:
            fn(kind, payload)
        except Exception:
            logger.debug("Mixer emit failed for %s", kind, exc_info=True)

    # ------------------------------------------------------------------
    # State Snapshot
    # ------------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        with self._lock:
            tracks_out: list[dict[str, Any]] = []
            for tid in self._track_order:
                t_info = self._tracks.get(tid)
                if t_info is None:
                    continue
                tracks_out.append(
                    {
                        "track_id": tid,
                        "label": t_info["label"],
                        "kind": t_info["kind"],
                        "gain": round(float(t_info["gain"]), 4),
                        "mute": bool(t_info["mute"]),
                        "solo": bool(t_info["solo"]),
                        "peak": round(float(self._track_peaks.get(tid, 0.0)), 4),
                    }
                )
            return {
                "loading": self._loading,
                "exporting": self._exporting,
                "load_error": self._load_error,
                "has_session": self._duration_sec > 0.0 and bool(tracks_out),
                "has_original": self._has_original,
                "title": self._active_title,
                "model_name": self._active_model,
                "default_save_dir": self._default_save_dir,
                "sample_rate": self._sample_rate,
                "duration_sec": round(self._duration_sec, 4),
                "position_sec": round(self._position_sec, 4),
                "playing": self._playing,
                "ab_mode": self._ab_mode,
                "level_match": self._level_match,
                "master_gain": round(self._master_gain, 4),
                "loop_enabled": self._loop_enabled,
                "loop_start_sec": self._loop_start_sec,
                "loop_end_sec": self._loop_end_sec,
                "attenuation_factor": round(self._attenuation_factor, 4),
                "clipped": self._clipped,
                "master_peak_l": round(self._master_peak_l, 4),
                "master_peak_r": round(self._master_peak_r, 4),
                "waveform_peaks": list(self._waveform_peaks),
                "tracks": tracks_out,
                "warnings": list(self._warnings),
            }

    def _require_active_session_locked(self) -> None:
        if self._duration_sec <= 0.0 or not self._tracks:
            raise ControllerError("NO_SESSION", "No audio session loaded in mixer")

    # ------------------------------------------------------------------
    # Session Loading
    # ------------------------------------------------------------------

    def open_job(self, job_id: str) -> dict[str, Any]:
        job = next((j for j in self.queue_manager.jobs if j.id == job_id), None)
        if job is None:
            raise ControllerError("JOB_NOT_FOUND", f"Unknown job id: {job_id!r}")
        if job.status != JobStatus.FINISHED:
            raise ControllerError("JOB_NOT_FINISHED", "Only finished jobs can be opened in the mixer")
        meta = self.model_manager.get_model(job.model_id)
        try:
            req = build_session_from_job(job, model_display_name=meta.name if meta else job.model_id)
        except ContractValidationError as exc:
            raise ControllerError(exc.code, str(exc)) from exc
        except Exception as exc:
            raise ControllerError("OPEN_SESSION_FAILED", str(exc)) from exc
        return self.open_session(req, default_save_dir=job.output_dir)

    def open_manifest(self, manifest_path: str, original_file: str | None = None) -> dict[str, Any]:
        p = Path(str(manifest_path).strip())
        if not p.is_file():
            raise ControllerError("FILE_NOT_FOUND", f"Manifest file not found: {p}")
        orig = Path(original_file) if original_file else None
        try:
            req = build_session_from_manifest(p, original_override=orig)
        except ContractValidationError as exc:
            raise ControllerError(exc.code, str(exc)) from exc
        except Exception as exc:
            raise ControllerError("INVALID_MANIFEST", str(exc)) from exc
        return self.open_session(req, default_save_dir=str(p.parent))

    def open_session(self, request: MixerSessionRequest, *, default_save_dir: str = "") -> dict[str, Any]:
        with self._lock:
            self._load_seq += 1
            seq = self._load_seq
            self._loading = True
            self._load_error = ""
            self._active_title = request.title
            self._active_model = request.model_name
            self._default_save_dir = default_save_dir
            self._playing = False
            self._duration_sec = 0.0
            self._position_sec = 0.0
            self._loop_enabled = False
            self._loop_start_sec = None
            self._loop_end_sec = None
            self._clipped = False
            self._master_peak_l = 0.0
            self._master_peak_r = 0.0
            self._waveform_peaks = ()
            self._tracks.clear()
            self._track_order.clear()
            self._track_peaks.clear()
            master_gain = self._master_gain
            level_match = self._level_match
            loading_snap = self.state()

        self._emit("mixer", loading_snap)

        def _worker() -> None:
            try:
                if self.client.is_alive:
                    self.client.stop_playback()
                info = self.client.load_session(request)
                self.client.set_master_gain(master_gain)
                self.client.set_level_match(level_match)
            except Exception as exc:
                with self._lock:
                    if seq != self._load_seq or self._closing:
                        return
                    self._loading = False
                    self._load_error = str(exc)
                    snap = self.state()
                self._emit("mixer", snap)
                self._emit("error", {"message": str(exc)})
                return

            with self._lock:
                if seq != self._load_seq or self._closing:
                    return
                self._apply_loaded_info_locked(info)
                snap = self.state()
            self._emit("mixer", snap)

        threading.Thread(target=_worker, name="webui-mixer-load", daemon=True).start()
        return loading_snap

    def _apply_loaded_info_locked(self, info: MixerLoadedInfo) -> None:
        self._loading = False
        self._load_error = ""
        self._sample_rate = info.sample_rate
        self._duration_sec = info.duration_sec
        self._position_sec = 0.0
        self._waveform_peaks = info.waveform_peaks
        self._attenuation_factor = info.attenuation_factor
        self._has_original = any(t.kind == "original" for t in info.tracks)
        self._ab_mode = "mix"
        self._warnings = list(info.warnings)
        self._tracks.clear()
        self._track_order.clear()
        self._track_peaks.clear()
        for tr in info.tracks:
            if tr.kind == "original":
                continue
            self._track_order.append(tr.track_id)
            self._tracks[tr.track_id] = {
                "track_id": tr.track_id,
                "label": tr.label,
                "kind": tr.kind,
                "gain": float(tr.gain),
                "mute": bool(tr.mute),
                "solo": bool(tr.solo),
            }
            self._track_peaks[tr.track_id] = 0.0

    # ------------------------------------------------------------------
    # Transport & Routing Controls
    # ------------------------------------------------------------------

    def play(self) -> dict[str, Any]:
        with self._lock:
            self._require_active_session_locked()
        try:
            self.client.play()
        except Exception as exc:
            raise ControllerError("PLAYER_ERROR", str(exc)) from exc
        with self._lock:
            self._playing = True
            snap = self.state()
        self._emit("mixer", snap)
        return snap

    def pause(self) -> dict[str, Any]:
        with self._lock:
            self._require_active_session_locked()
        try:
            self.client.pause()
        except Exception as exc:
            raise ControllerError("PLAYER_ERROR", str(exc)) from exc
        with self._lock:
            self._playing = False
            snap = self.state()
        self._emit("mixer", snap)
        return snap

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if not self._tracks or self._duration_sec <= 0.0:
                return self.state()
        try:
            self.client.stop_playback()
        except Exception as exc:
            raise ControllerError("PLAYER_ERROR", str(exc)) from exc
        with self._lock:
            self._playing = False
            self._position_sec = 0.0
            self._clipped = False
            self._master_peak_l = 0.0
            self._master_peak_r = 0.0
            for tid in self._track_peaks:
                self._track_peaks[tid] = 0.0
            snap = self.state()
        self._emit("mixer", snap)
        return snap

    def seek(self, sec: object) -> dict[str, Any]:
        with self._lock:
            self._require_active_session_locked()
            target = _require_finite_float(sec, "INVALID_SEEK", "seek position")
            clamped = max(0.0, min(self._duration_sec, target))
        try:
            actual = self.client.seek(clamped)
        except Exception as exc:
            raise ControllerError("PLAYER_ERROR", str(exc)) from exc
        with self._lock:
            self._position_sec = max(0.0, min(self._duration_sec, float(actual)))
            snap = self.state()
        self._emit("mixer", snap)
        return snap

    def set_track(
        self,
        track_id: str,
        *,
        gain: object | None = None,
        mute: object | None = None,
        solo: object | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_active_session_locked()
            tr = self._tracks.get(track_id)
            if tr is None:
                raise ControllerError("UNKNOWN_TRACK", f"Unknown mixer track_id: {track_id!r}")
            gain_val: float | None = None
            if gain is not None:
                gain_val = _require_finite_float(gain, "INVALID_GAIN", "track gain")
                if gain_val < MIN_TRACK_GAIN or gain_val > MAX_TRACK_GAIN:
                    raise ControllerError(
                        "INVALID_GAIN", f"Track gain must be between {MIN_TRACK_GAIN} and {MAX_TRACK_GAIN}"
                    )
            mute_val: bool | None = None
            if mute is not None:
                if not isinstance(mute, bool):
                    raise ControllerError("INVALID_SETTING", "mute must be a boolean")
                mute_val = mute
            solo_val: bool | None = None
            if solo is not None:
                if not isinstance(solo, bool):
                    raise ControllerError("INVALID_SETTING", "solo must be a boolean")
                solo_val = solo

        try:
            self.client.set_track(track_id, gain=gain_val, mute=mute_val, solo=solo_val)
        except Exception as exc:
            raise ControllerError("PLAYER_ERROR", str(exc)) from exc

        with self._lock:
            tr = self._tracks.get(track_id)
            if tr is not None:
                if gain_val is not None:
                    tr["gain"] = gain_val
                if mute_val is not None:
                    tr["mute"] = mute_val
                if solo_val is not None:
                    tr["solo"] = solo_val
            snap = self.state()
        self._emit("mixer", snap)
        return snap

    def set_master(self, gain: object) -> dict[str, Any]:
        val = _require_finite_float(gain, "INVALID_GAIN", "master gain")
        if val < 0.0 or val > 1.0:
            raise ControllerError("INVALID_GAIN", "Master gain must be between 0.0 and 1.0")
        with self._lock:
            self._master_gain = val
            self.settings.preview_master_volume = val
            self.settings_manager.save()
        if self.client.is_alive:
            try:
                self.client.set_master_gain(val)
            except Exception as exc:
                raise ControllerError("PLAYER_ERROR", str(exc)) from exc
        with self._lock:
            snap = self.state()
        self._emit("mixer", snap)
        return snap

    def set_ab(self, mode: str) -> dict[str, Any]:
        if mode not in ("mix", "original"):
            raise ControllerError("INVALID_AB_MODE", f"Invalid A/B mode: {mode!r}")
        ab_mode: AbMode = "original" if mode == "original" else "mix"
        with self._lock:
            self._require_active_session_locked()
            if not self._has_original:
                raise ControllerError("NO_ORIGINAL", "Current mixer session has no original reference track")
        try:
            self.client.set_ab_mode(ab_mode)
        except Exception as exc:
            raise ControllerError("PLAYER_ERROR", str(exc)) from exc
        with self._lock:
            self._ab_mode = ab_mode
            snap = self.state()
        self._emit("mixer", snap)
        return snap

    def set_level_match(self, enabled: object) -> dict[str, Any]:
        if not isinstance(enabled, bool):
            raise ControllerError("INVALID_SETTING", "level_match must be a boolean")
        with self._lock:
            self._level_match = enabled
            self.settings.preview_level_match = enabled
            self.settings_manager.save()
        if self.client.is_alive:
            try:
                self.client.set_level_match(enabled)
            except Exception as exc:
                raise ControllerError("PLAYER_ERROR", str(exc)) from exc
        with self._lock:
            snap = self.state()
        self._emit("mixer", snap)
        return snap

    def set_loop(self, enabled: object, start_sec: object | None = None, end_sec: object | None = None) -> dict[str, Any]:
        if not isinstance(enabled, bool):
            raise ControllerError("INVALID_LOOP", "loop enabled flag must be a boolean")
        with self._lock:
            self._require_active_session_locked()
            s_val = (
                _require_finite_float(start_sec, "INVALID_LOOP", "loop start_sec") if start_sec is not None else None
            )
            e_val = _require_finite_float(end_sec, "INVALID_LOOP", "loop end_sec") if end_sec is not None else None
            if s_val is not None:
                s_val = max(0.0, min(self._duration_sec, s_val))
            if e_val is not None:
                e_val = max(0.0, min(self._duration_sec, e_val))
            if enabled:
                eff_s = 0.0 if s_val is None else s_val
                eff_e = self._duration_sec if e_val is None else e_val
                if (eff_e - eff_s) < MIN_LOOP_SPAN_SEC:
                    raise ControllerError(
                        "INVALID_LOOP",
                        f"Loop range must be at least {MIN_LOOP_SPAN_SEC:.1f}s (start <= end)",
                    )
                s_val, e_val = eff_s, eff_e

        try:
            self.client.set_loop(enabled, start_sec=s_val, end_sec=e_val)
        except Exception as exc:
            raise ControllerError("PLAYER_ERROR", str(exc)) from exc

        with self._lock:
            self._loop_enabled = enabled
            self._loop_start_sec = s_val
            self._loop_end_sec = e_val
            snap = self.state()
        self._emit("mixer", snap)
        return snap

    def export_mix(self, output_path: str, fmt: str | None = None) -> dict[str, Any]:
        raw_out = str(output_path).strip()
        if not raw_out:
            raise ControllerError("INVALID_PATH", "Output file path is required")
        target = Path(raw_out)
        if fmt is not None and fmt.strip():
            try:
                resolved_fmt = AudioExportFormat(fmt.strip())
            except ValueError as exc:
                raise ControllerError("INVALID_FORMAT", f"Unsupported export format: {fmt!r}") from exc
        else:
            resolved_fmt = infer_export_format_from_path(target)

        with self._lock:
            self._require_active_session_locked()
            if not self.client.is_alive:
                raise ControllerError("PLAYER_OFFLINE", "Audio player process is not running")
            self._exporting = True
        self._emit("mixer", self.state())
        try:
            peak, atten = self.client.export_mix(target, resolved_fmt)
        except Exception as exc:
            raise ControllerError("EXPORT_FAILED", str(exc)) from exc
        finally:
            with self._lock:
                self._exporting = False
            self._emit("mixer", self.state())

        return {
            "path": str(target),
            "format": resolved_fmt.value,
            "peak": round(float(peak), 4),
            "attenuation": round(float(atten), 4),
        }

    # ------------------------------------------------------------------
    # Telemetry Pump & Lifecycle
    # ------------------------------------------------------------------

    def pump(self) -> None:
        """Drains player events and emits coalesced telemetry at most once per interval (~25 Hz)."""
        if self._closing:
            return
        latest_tel: PlayerTelemetry | None = None
        ended = False
        error_msg: str | None = None

        while True:
            try:
                ev = self.client.events.get_nowait()
            except queue.Empty:
                break
            if ev.kind == "ended":
                ended = True
            elif ev.kind == "telemetry" and ev.telemetry is not None:
                latest_tel = ev.telemetry
            elif ev.kind in ("error", "stopped") and ev.error:
                error_msg = ev.error

        emit_snap: dict[str, Any] | None = None
        if ended or latest_tel is not None:
            now = time.monotonic()
            with self._lock:
                if ended:
                    self._playing = False
                    self._position_sec = self._duration_sec
                    self._master_peak_l = 0.0
                    self._master_peak_r = 0.0
                    for tid in self._track_peaks:
                        self._track_peaks[tid] = 0.0
                    self._last_tel_emit = now
                    self._last_emitted_sig = (False, self._ab_mode, self._clipped)
                    emit_snap = self.state()
                elif latest_tel is not None:
                    self._position_sec = latest_tel.position_sec
                    self._playing = latest_tel.playing
                    self._ab_mode = latest_tel.ab_mode
                    self._master_peak_l = latest_tel.master_peak_l
                    self._master_peak_r = latest_tel.master_peak_r
                    self._clipped = latest_tel.clipped
                    for tid, peak in latest_tel.track_peaks.items():
                        self._track_peaks[tid] = peak
                    sig = (self._playing, self._ab_mode, self._clipped)
                    if sig != self._last_emitted_sig or (now - self._last_tel_emit) >= self._telemetry_interval_sec:
                        self._last_tel_emit = now
                        self._last_emitted_sig = sig
                        emit_snap = self.state()

        if emit_snap is not None:
            self._emit("mixer", emit_snap)
        if error_msg:
            self._emit("error", {"message": error_msg})

    def close(self) -> None:
        with self._lock:
            self._closing = True
        with contextlib.suppress(Exception):
            self.client.stop()
