"""Thin-GUI IPC client managing the external audio_engine player subprocess."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import cast, final

from app.audio_engine.contracts import (
    AbMode,
    MixerLoadedInfo,
    MixerSessionRequest,
    PlayerTelemetry,
    TrackSource,
)
from app.core.logging import get_logger
from app.core.paths import get_player_script_path, get_python_exe, get_src_dir, is_usable_external_python
from app.inference.process_control import ChildProcessHandle, spawn_contained_child
from app.inference.protocol import AudioExportFormat

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PlayerEvent:
    kind: str  # "telemetry" | "ended" | "error" | "stopped"
    telemetry: PlayerTelemetry | None = None
    error: str | None = None


@final
class AudioPlayerClient:
    """Thread-safe GUI-side controller for the isolated audio player child process."""

    def __init__(
        self,
        *,
        python_exe: Path | None = None,
        player_script: Path | None = None,
        src_dir: Path | None = None,
    ) -> None:
        self.python_exe: Path = python_exe if python_exe is not None else get_python_exe()
        self.player_script: Path = player_script if player_script is not None else get_player_script_path()
        self.src_dir: Path = src_dir if src_dir is not None else get_src_dir()

        self._lock: threading.Lock = threading.Lock()
        self._proc: ChildProcessHandle | None = None
        self._generation_id: int = 0
        self._running: bool = False
        self._ready_event: threading.Event | None = None
        self._pending: dict[str, tuple[threading.Event, dict[str, object]]] = {}
        self.events: queue.Queue[PlayerEvent] = queue.Queue()

    @property
    def is_alive(self) -> bool:
        with self._lock:
            return self._running and self._proc is not None and self._proc.poll() is None

    def start(self, timeout_sec: float = 10.0) -> bool:
        with self._lock:
            if self._running and self._proc is not None and self._proc.poll() is None:
                return True
        if not is_usable_external_python(self.python_exe):
            logger.error("External Python runtime unusable for audio player: %s", self.python_exe)
            return False
        if not self.player_script.is_file():
            logger.error("Player script missing: %s", self.player_script)
            return False

        self.stop()
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(self.src_dir)

        with self._lock:
            self._generation_id += 1
            gen_id = self._generation_id
            ready_ev = threading.Event()
            self._ready_event = ready_ev
            self._running = True
            proc = spawn_contained_child(
                [str(self.python_exe), str(self.player_script), "--serve", "--generation", str(gen_id)],
                cwd=self.src_dir.parent,
                env=env,
            )
            self._proc = proc

        threading.Thread(target=self._read_stdout, args=(proc, gen_id), daemon=True, name="player-stdout").start()
        threading.Thread(target=self._read_stderr, args=(proc, gen_id), daemon=True, name="player-stderr").start()

        if not ready_ev.wait(timeout=timeout_sec):
            logger.error("Audio player subprocess timed out waiting for READY")
            self.stop()
            return False
        return self.is_alive

    def _read_stdout(self, proc: ChildProcessHandle, gen_id: int) -> None:
        stdout = proc.stdout
        if stdout is None:
            return
        try:
            for raw in stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = cast(dict[str, object], json.loads(line))
                except json.JSONDecodeError:
                    continue
                if msg.get("generation_id") != gen_id:
                    continue
                kind = msg.get("kind")
                if kind == "event":
                    self._handle_event(str(msg.get("event", "")), cast(dict[str, object], msg.get("payload") or {}))
                elif kind == "response":
                    req_id = str(msg.get("req_id", ""))
                    with self._lock:
                        pending = self._pending.pop(req_id, None)
                    if pending is not None:
                        ev, box = pending
                        box.update(msg)
                        ev.set()
        finally:
            self._fail_pending_and_mark_dead(proc, gen_id)

    def _read_stderr(self, proc: ChildProcessHandle, gen_id: int) -> None:
        stderr = proc.stderr
        if stderr is None:
            return
        try:
            for raw in stderr:
                text = raw.strip()
                if text:
                    logger.debug("[player g%d] %s", gen_id, text)
        except Exception:
            pass

    def _fail_pending_and_mark_dead(self, proc: ChildProcessHandle, gen_id: int) -> None:
        with self._lock:
            if self._proc is proc and self._generation_id == gen_id:
                self._running = False
            pending = list(self._pending.values())
            self._pending.clear()
        for ev, box in pending:
            box["ok"] = False
            box["error"] = "Audio player process stopped"
            ev.set()
        if self._ready_event is not None:
            self._ready_event.set()

    def _handle_event(self, event: str, payload: dict[str, object]) -> None:
        if event == "ready":
            if self._ready_event is not None:
                self._ready_event.set()
            return
        if event == "telemetry":
            ab_raw = str(payload.get("ab_mode", "mix"))
            ab: AbMode = "original" if ab_raw == "original" else "mix"
            peaks_raw = payload.get("track_peaks")
            peaks: dict[str, float] = {}
            if isinstance(peaks_raw, dict):
                for k, v in cast(dict[str, object], peaks_raw).items():
                    if isinstance(v, (int, float)):
                        peaks[str(k)] = float(v)
            tel = PlayerTelemetry(
                position_sec=float(cast(int | float, payload.get("position_sec", 0.0))),
                duration_sec=float(cast(int | float, payload.get("duration_sec", 0.0))),
                playing=bool(payload.get("playing", False)),
                ab_mode=ab,
                level_match=bool(payload.get("level_match", True)),
                master_gain=float(cast(int | float, payload.get("master_gain", 1.0))),
                track_peaks=peaks,
                master_peak_l=float(cast(int | float, payload.get("master_peak_l", 0.0))),
                master_peak_r=float(cast(int | float, payload.get("master_peak_r", 0.0))),
                clipped=bool(payload.get("clipped", False)),
            )
            self.events.put(PlayerEvent(kind="telemetry", telemetry=tel))
        elif event == "ended":
            self.events.put(PlayerEvent(kind="ended"))

    def _call(self, command: str, args: dict[str, object] | None = None, *, timeout_sec: float = 60.0) -> dict[str, object]:
        if not self.is_alive and not self.start():
            raise RuntimeError("Could not start audio player runtime")
        req_id = uuid.uuid4().hex
        ev = threading.Event()
        box: dict[str, object] = {}
        line = json.dumps({"req_id": req_id, "command": command, "args": args or {}}, allow_nan=False) + "\n"
        with self._lock:
            proc = self._proc
            if proc is None or proc.stdin is None or not self._running:
                raise RuntimeError("Audio player process is not running")
            self._pending[req_id] = (ev, box)
            try:
                _ = proc.stdin.write(line)
                _ = proc.stdin.flush()
            except Exception as exc:
                _ = self._pending.pop(req_id, None)
                raise RuntimeError(f"Failed to send {command}: {exc}") from exc

        if not ev.wait(timeout=timeout_sec):
            with self._lock:
                _ = self._pending.pop(req_id, None)
            raise TimeoutError(f"Audio player timed out on {command!r}")
        if not box.get("ok"):
            raise RuntimeError(str(box.get("error") or f"Audio player command {command!r} failed"))
        return cast(dict[str, object], box.get("data") or {})

    def load_session(self, request: MixerSessionRequest, *, timeout_sec: float = 60.0) -> MixerLoadedInfo:
        data = self._call("load_tracks", {"session": request.to_dict()}, timeout_sec=timeout_sec)
        tracks = tuple(TrackSource.from_dict(x) for x in cast(list[object], data.get("tracks") or []))
        peaks = tuple(float(cast(int | float, x)) for x in cast(list[object], data.get("waveform_peaks") or []))
        warnings = tuple(str(w) for w in cast(list[object], data.get("warnings") or []))
        return MixerLoadedInfo(
            duration_sec=float(cast(int | float, data.get("duration_sec", 0.0))),
            sample_rate=int(cast(int | float, data.get("sample_rate", 44100))),
            tracks=tracks,
            waveform_peaks=peaks,
            attenuation_factor=float(cast(int | float, data.get("attenuation_factor", 1.0))),
            backend_name=str(data.get("backend_name", "")),
            warnings=warnings,
        )

    def play(self) -> None:
        _ = self._call("play", timeout_sec=10.0)

    def pause(self) -> None:
        _ = self._call("pause", timeout_sec=10.0)

    def stop_playback(self) -> None:
        if self.is_alive:
            _ = self._call("stop", timeout_sec=10.0)

    def seek(self, sec: float) -> float:
        data = self._call("seek", {"sec": float(sec)}, timeout_sec=10.0)
        return float(cast(int | float, data.get("position_sec", 0.0)))

    def set_ab_mode(self, mode: AbMode) -> None:
        _ = self._call("set_ab", {"mode": mode}, timeout_sec=10.0)

    def set_level_match(self, enabled: bool) -> None:
        _ = self._call("set_level_match", {"enabled": bool(enabled)}, timeout_sec=10.0)

    def set_master_gain(self, gain: float) -> None:
        _ = self._call("set_master", {"gain": float(gain)}, timeout_sec=10.0)

    def set_track(
        self, track_id: str, *, gain: float | None = None, mute: bool | None = None, solo: bool | None = None
    ) -> None:
        _ = self._call("set_track", {"track_id": track_id, "gain": gain, "mute": mute, "solo": solo}, timeout_sec=10.0)

    def set_loop(self, enabled: bool, *, start_sec: float | None = None, end_sec: float | None = None) -> None:
        _ = self._call(
            "set_loop",
            {"enabled": bool(enabled), "start_sec": start_sec, "end_sec": end_sec},
            timeout_sec=10.0,
        )

    def export_mix(self, output_path: Path, fmt: AudioExportFormat, *, timeout_sec: float = 120.0) -> tuple[float, float]:
        data = self._call(
            "export_mix",
            {"output_path": str(output_path), "format": fmt.value},
            timeout_sec=timeout_sec,
        )
        return (
            float(cast(int | float, data.get("peak", 0.0))),
            float(cast(int | float, data.get("attenuation", 1.0))),
        )

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._running = False
            pending = list(self._pending.values())
            self._pending.clear()
        for ev, box in pending:
            box["ok"] = False
            box["error"] = "Audio player stopped"
            ev.set()
        if proc is None:
            return
        with contextlib.suppress(Exception):
            if proc.stdin is not None:
                _ = proc.stdin.write(json.dumps({"req_id": "shutdown", "command": "shutdown", "args": {}}) + "\n")
                _ = proc.stdin.flush()
        with contextlib.suppress(Exception):
            _ = proc.wait(timeout=1.5)
        with contextlib.suppress(Exception):
            proc.close()
