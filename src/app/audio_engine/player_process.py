"""Isolated audio playback subprocess running inside the external Python runtime."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import ctypes.wintypes as wt
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, cast, final

import numpy as np
from numpy.typing import NDArray

from app.audio_engine.contracts import AbMode, MixerSessionRequest
from app.audio_engine.mixer import StemMixerEngine, encode_audio_file
from app.inference.protocol import AudioExportFormat

if sys.platform == "win32":
    os.environ["PATH"] += os.pathsep + os.path.dirname(sys.executable)

PullBlockFn = Callable[[int], tuple[NDArray[np.float32], bool]]


class AudioOutputSink(Protocol):
    backend_name: str

    def start(self) -> None: ...
    def pause(self) -> None: ...
    def close(self) -> None: ...


@final
class SoundDeviceSink:
    """Primary low-latency PortAudio/WASAPI stereo float32 sink via sounddevice."""

    def __init__(self, sample_rate: int, pull_fn: PullBlockFn, on_eof: Callable[[], None]) -> None:
        import sounddevice as sd  # pyright: ignore[reportMissingImports]

        sd_any: Any = sd
        self._sd: Any = sd_any
        self._sample_rate: int = int(sample_rate)
        self._pull_fn: PullBlockFn = pull_fn
        self._on_eof: Callable[[], None] = on_eof
        self._stream: Any = None
        dev_info: Any = sd_any.query_devices(kind="output")
        dev_name = (
            str(cast(dict[str, object], dev_info).get("name", "PortAudio"))
            if isinstance(dev_info, dict)
            else "PortAudio"
        )
        self.backend_name: str = f"sounddevice ({dev_name})"

    def _callback(self, outdata: NDArray[np.float32], frames: int, _time_info: object, _status: object) -> None:
        block, eof = self._pull_fn(frames)
        outdata[:] = block
        if eof:
            self._on_eof()

    def start(self) -> None:
        if self._stream is None:
            self._stream = self._sd.OutputStream(
                samplerate=self._sample_rate,
                channels=2,
                dtype="float32",
                blocksize=1024,
                callback=self._callback,
            )
        if not self._stream.active:
            self._stream.start()

    def pause(self) -> None:
        if self._stream is not None and self._stream.active:
            with contextlib.suppress(Exception):
                self._stream.stop()

    def close(self) -> None:
        if self._stream is not None:
            with contextlib.suppress(Exception):
                self._stream.stop()
            with contextlib.suppress(Exception):
                self._stream.close()
            self._stream = None


if sys.platform == "win32":

    @final
    class _WAVEFORMATEX(ctypes.Structure):
        _fields_ = [
            ("wFormatTag", wt.WORD),
            ("nChannels", wt.WORD),
            ("nSamplesPerSec", wt.DWORD),
            ("nAvgBytesPerSec", wt.DWORD),
            ("nBlockAlign", wt.WORD),
            ("wBitsPerSample", wt.WORD),
            ("cbSize", wt.WORD),
        ]

    @final
    class _WAVEHDR(ctypes.Structure):
        _fields_ = [
            ("lpData", ctypes.c_char_p),
            ("dwBufferLength", wt.DWORD),
            ("dwBytesRecorded", wt.DWORD),
            ("dwUser", wt.DWORD),
            ("dwFlags", wt.DWORD),
            ("dwLoops", wt.DWORD),
            ("lpNext", ctypes.c_void_p),
            ("reserved", wt.DWORD),
        ]

    @final
    class WinmmWaveOutSink:
        """Pure-Windows ctypes winmm waveOut fallback (PCM 16-bit stereo) when sounddevice is unavailable."""

        backend_name: str = "winmm (PCM16 fallback)"

        def __init__(self, sample_rate: int, pull_fn: PullBlockFn, on_eof: Callable[[], None]) -> None:
            self._sr = int(sample_rate)
            self._pull = pull_fn
            self._on_eof = on_eof
            self._winmm = ctypes.WinDLL("winmm", use_last_error=True)
            self._h_waveout = wt.HANDLE()
            self._stop = threading.Event()
            self._thread: threading.Thread | None = None

        def start(self) -> None:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            fmt = _WAVEFORMATEX(1, 2, self._sr, self._sr * 4, 4, 16, 0)
            rc = self._winmm.waveOutOpen(ctypes.byref(self._h_waveout), 0xFFFFFFFF, ctypes.byref(fmt), 0, 0, 0)
            if rc != 0:
                raise RuntimeError(f"winmm waveOutOpen failed with code {rc}")
            self._thread = threading.Thread(target=self._pump, name="winmm-player", daemon=True)
            self._thread.start()

        def _pump(self) -> None:
            frames = 2048
            n_bufs = 4
            buf_size = frames * 4
            raw_bufs = [ctypes.create_string_buffer(buf_size) for _ in range(n_bufs)]
            hdrs = [_WAVEHDR(ctypes.cast(b, ctypes.c_char_p), buf_size, 0, 0, 0, 0, 0, 0) for b in raw_bufs]
            hdr_sz = ctypes.sizeof(_WAVEHDR)
            for h in hdrs:
                self._winmm.waveOutPrepareHeader(self._h_waveout, ctypes.byref(h), hdr_sz)
            try:
                while not self._stop.is_set():
                    any_written = False
                    for i, h in enumerate(hdrs):
                        if self._stop.is_set():
                            break
                        if h.dwFlags & 0x00000010:  # WHDR_INQUEUE
                            continue
                        block, eof = self._pull(frames)
                        pcm = (np.clip(block, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                        _ = ctypes.memmove(raw_bufs[i], pcm, len(pcm))
                        h.dwBufferLength = len(pcm)
                        self._winmm.waveOutWrite(self._h_waveout, ctypes.byref(h), hdr_sz)
                        any_written = True
                        if eof:
                            self._on_eof()
                    time.sleep(0.01 if not any_written else 0.005)
            finally:
                with contextlib.suppress(Exception):
                    self._winmm.waveOutReset(self._h_waveout)
                for h in hdrs:
                    with contextlib.suppress(Exception):
                        self._winmm.waveOutUnprepareHeader(self._h_waveout, ctypes.byref(h), hdr_sz)
                with contextlib.suppress(Exception):
                    self._winmm.waveOutClose(self._h_waveout)

        def pause(self) -> None:
            self.close()

        def close(self) -> None:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=1.0)
                self._thread = None
else:

    @final
    class WinmmWaveOutSink:
        backend_name: str = "silent-noop"

        def __init__(self, sample_rate: int, pull_fn: PullBlockFn, on_eof: Callable[[], None]) -> None:
            _ = sample_rate, pull_fn, on_eof

        def start(self) -> None:
            pass

        def pause(self) -> None:
            pass

        def close(self) -> None:
            pass


def _open_sink(sample_rate: int, pull_fn: PullBlockFn, on_eof: Callable[[], None]) -> AudioOutputSink:
    try:
        return SoundDeviceSink(sample_rate, pull_fn, on_eof)
    except Exception:
        return WinmmWaveOutSink(sample_rate, pull_fn, on_eof)


def handle_serve(generation_id: int) -> None:
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    write_lock = threading.Lock()
    state_lock = threading.Lock()
    stop_event = threading.Event()
    engine_ref: list[StemMixerEngine | None] = [None]
    sink_ref: list[AudioOutputSink | None] = [None]

    def _emit(payload: dict[str, object]) -> None:
        payload["generation_id"] = generation_id
        line = json.dumps(payload, allow_nan=False) + "\n"
        with write_lock:
            _ = real_stdout.write(line)
            _ = real_stdout.flush()

    def _reply(req_id: str, ok: bool, data: object = None, error: str | None = None) -> None:
        _emit({"kind": "response", "req_id": req_id, "ok": ok, "data": data, "error": error})

    def _pull(frames: int) -> tuple[NDArray[np.float32], bool]:
        with state_lock:
            eng = engine_ref[0]
        if eng is None:
            return np.zeros((frames, 2), dtype=np.float32), False
        return eng.render_block(frames)

    def _on_eof() -> None:
        _emit({"kind": "event", "event": "ended", "payload": {}})

    def _telemetry_loop() -> None:
        while not stop_event.is_set():
            time.sleep(0.04)
            with state_lock:
                eng = engine_ref[0]
            if eng is None:
                continue
            snap = eng.snapshot_telemetry()
            if snap.get("playing"):
                _emit({"kind": "event", "event": "telemetry", "payload": snap})

    threading.Thread(target=_telemetry_loop, name="player-telemetry", daemon=True).start()
    _emit({"kind": "event", "event": "ready", "payload": {}})

    def _close_session() -> None:
        sink = sink_ref[0]
        sink_ref[0] = None
        if sink is not None:
            with contextlib.suppress(Exception):
                sink.close()
        eng = engine_ref[0]
        engine_ref[0] = None
        if eng is not None:
            with contextlib.suppress(Exception):
                eng.close()

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req_id = ""
            try:
                msg = cast(dict[str, object], json.loads(line))
                req_id = str(msg.get("req_id", ""))
                cmd = str(msg.get("command", ""))
                args = cast(dict[str, object], msg.get("args") or {})
                if cmd == "shutdown":
                    _reply(req_id, True, {})
                    break
                if cmd == "load_tracks":
                    req = MixerSessionRequest.from_dict(args.get("session"))
                    new_eng = StemMixerEngine(req)
                    new_sink = _open_sink(new_eng.sample_rate, _pull, _on_eof)
                    with state_lock:
                        _close_session()
                        engine_ref[0] = new_eng
                        sink_ref[0] = new_sink
                    _reply(
                        req_id,
                        True,
                        {
                            "duration_sec": new_eng.duration_sec,
                            "sample_rate": new_eng.sample_rate,
                            "tracks": [t.to_dict() for t in new_eng.tracks()],
                            "waveform_peaks": list(new_eng.waveform_peaks),
                            "attenuation_factor": float(req.attenuation_factor),
                            "backend_name": new_sink.backend_name,
                            "warnings": list(req.warnings),
                        },
                    )
                elif cmd == "play":
                    with state_lock:
                        eng, sink = engine_ref[0], sink_ref[0]
                    if eng is not None and sink is not None:
                        eng.set_playing(True)
                        sink.start()
                        _emit({"kind": "event", "event": "telemetry", "payload": eng.snapshot_telemetry()})
                    _reply(req_id, True, {})
                elif cmd == "pause":
                    with state_lock:
                        eng, sink = engine_ref[0], sink_ref[0]
                    if eng is not None and sink is not None:
                        eng.set_playing(False)
                        sink.pause()
                        _emit({"kind": "event", "event": "telemetry", "payload": eng.snapshot_telemetry()})
                    _reply(req_id, True, {})
                elif cmd == "stop":
                    with state_lock:
                        eng, sink = engine_ref[0], sink_ref[0]
                    if eng is not None and sink is not None:
                        eng.stop()
                        sink.pause()
                        _emit({"kind": "event", "event": "telemetry", "payload": eng.snapshot_telemetry()})
                    _reply(req_id, True, {})
                elif cmd == "seek":
                    with state_lock:
                        eng = engine_ref[0]
                    if eng is not None:
                        pos = eng.seek(float(cast(int | float, args.get("sec", 0.0))))
                        _emit({"kind": "event", "event": "telemetry", "payload": eng.snapshot_telemetry()})
                        _reply(req_id, True, {"position_sec": pos})
                    else:
                        _reply(req_id, True, {"position_sec": 0.0})
                elif cmd == "set_ab":
                    with state_lock:
                        eng = engine_ref[0]
                    if eng is not None:
                        mode_raw = str(args.get("mode", "mix"))
                        mode: AbMode = "original" if mode_raw == "original" else "mix"
                        eng.set_ab_mode(mode)
                        _emit({"kind": "event", "event": "telemetry", "payload": eng.snapshot_telemetry()})
                    _reply(req_id, True, {})
                elif cmd == "set_level_match":
                    with state_lock:
                        eng = engine_ref[0]
                    if eng is not None:
                        eng.set_level_match(bool(args.get("enabled", True)))
                    _reply(req_id, True, {})
                elif cmd == "set_master":
                    with state_lock:
                        eng = engine_ref[0]
                    if eng is not None:
                        eng.set_master_gain(float(cast(int | float, args.get("gain", 1.0))))
                    _reply(req_id, True, {})
                elif cmd == "set_track":
                    with state_lock:
                        eng = engine_ref[0]
                    if eng is not None:
                        eng.set_track(
                            str(args["track_id"]),
                            gain=None if "gain" not in args or args["gain"] is None else float(cast(int | float, args["gain"])),
                            mute=None if "mute" not in args or args["mute"] is None else bool(args["mute"]),
                            solo=None if "solo" not in args or args["solo"] is None else bool(args["solo"]),
                        )
                    _reply(req_id, True, {})
                elif cmd == "set_loop":
                    with state_lock:
                        eng = engine_ref[0]
                    if eng is not None:
                        s_raw = args.get("start_sec")
                        e_raw = args.get("end_sec")
                        eng.set_loop(
                            bool(args.get("enabled", False)),
                            start_sec=None if s_raw is None else float(cast(int | float, s_raw)),
                            end_sec=None if e_raw is None else float(cast(int | float, e_raw)),
                        )
                    _reply(req_id, True, {})
                elif cmd == "export_mix":
                    with state_lock:
                        eng = engine_ref[0]
                    if eng is None:
                        _reply(req_id, False, None, "No active mixer session")
                    else:
                        out_path = Path(str(args["output_path"]))
                        fmt = AudioExportFormat(str(args.get("format", AudioExportFormat.WAV_24.value)))
                        peak, atten = eng.render_custom_mix_to_file(out_path, fmt)
                        _reply(req_id, True, {"output_path": str(out_path), "peak": peak, "attenuation": atten})
                else:
                    _reply(req_id, False, None, f"Unknown command: {cmd!r}")
            except Exception as exc:
                _reply(req_id, False, None, f"{type(exc).__name__}: {exc}")
    finally:
        stop_event.set()
        with state_lock:
            _close_session()
        _ = encode_audio_file  # Keep export helper referenced cleanly.


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated Stem Mixer Player Process")
    _ = parser.add_argument("--serve", action="store_true")
    _ = parser.add_argument("--generation", type=int, default=1)
    args = parser.parse_args()
    if args.serve:
        handle_serve(int(args.generation))


if __name__ == "__main__":
    main()
