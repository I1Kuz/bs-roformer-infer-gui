"""Real-time and offline sample-accurate multi-stem mixer (runs inside external Python runtime)."""

from __future__ import annotations

import contextlib
import shutil
import subprocess as sp
import tempfile
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import final

import numpy as np
import soundfile as sf
import soxr
from numpy.typing import NDArray

from app.audio_engine.contracts import MAX_TRACK_GAIN, MIN_TRACK_GAIN, AbMode, MixerSessionRequest, TrackSource
from app.inference.protocol import AudioExportFormat

_CROSSFADE_SEC = 0.008
_MAX_RAM_BUFFER_BYTES = 512 * 1024 * 1024  # Spills to temp memmap when all tracks exceed 512 MB float32.
_WAVEFORM_BUCKETS = 600


@dataclass(slots=True)
class _TrackChannelState:
    spec: TrackSource
    data: NDArray[np.float32]  # shape (total_frames, 2), in-memory or mmap


def decode_audio_file(path: Path) -> tuple[NDArray[np.float32], int]:
    """Decodes an audio file into stereo float32 (N, 2) + sample_rate, using ffmpeg fallback when needed."""
    try:
        arr, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as read_err:
        try:
            proc = sp.run(
                ["ffmpeg", "-y", "-i", str(path), "-f", "wav", "pipe:1"],
                check=True,
                stdout=sp.PIPE,
                stderr=sp.DEVNULL,
            )
            import io

            arr, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=True)
        except Exception:
            raise RuntimeError(f"Failed to decode audio {path}: {read_err}") from read_err

    audio = np.asarray(arr, dtype=np.float32)
    if audio.ndim != 2 or audio.shape[0] <= 0:
        raise ValueError(f"Audio file {path} is empty")
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def resample_stereo(audio: NDArray[np.float32], src_sr: int, dst_sr: int) -> NDArray[np.float32]:
    if src_sr == dst_sr:
        return audio
    out = np.asarray(soxr.resample(audio, float(src_sr), float(dst_sr), quality="HQ"), dtype=np.float32)
    if out.ndim == 1:
        out = np.repeat(out[:, np.newaxis], 2, axis=1)
    return np.ascontiguousarray(out, dtype=np.float32)


def compute_waveform_peaks(audio: NDArray[np.float32], buckets: int = _WAVEFORM_BUCKETS) -> tuple[float, ...]:
    """Computes normalized [0.0..1.0] downsampled amplitude envelope for thin-GUI Canvas rendering."""
    n = int(audio.shape[0])
    if n <= 0 or buckets <= 0:
        return ()
    count = min(buckets, n)
    edges = np.linspace(0, n, count + 1, dtype=np.int64)
    mono = np.max(np.abs(audio), axis=1)
    peaks: list[float] = []
    for i in range(count):
        s, e = int(edges[i]), int(edges[i + 1])
        peaks.append(float(np.max(mono[s:e])) if e > s else 0.0)
    max_val = max(peaks) if peaks else 0.0
    if max_val > 1.0 and max_val > 0.0:
        peaks = [min(1.0, p / max_val) for p in peaks]
    return tuple(round(p, 4) for p in peaks)


def encode_audio_file(data: NDArray[np.float32], sample_rate: int, output_path: Path, fmt: AudioExportFormat) -> None:
    """Writes stereo float32 audio using the application's standard export formats."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.ascontiguousarray(data, dtype=np.float32)
    if fmt == AudioExportFormat.MP3_320:
        temp_wav = output_path.with_suffix(".tmp.wav")
        sf.write(str(temp_wav), audio, sample_rate, subtype="FLOAT")
        try:
            _ = sp.run(
                ["ffmpeg", "-y", "-i", str(temp_wav), "-b:a", "320k", str(output_path)],
                check=True,
                stdout=sp.DEVNULL,
                stderr=sp.DEVNULL,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("FFmpeg is required for MP3 export") from exc
        finally:
            temp_wav.unlink(missing_ok=True)
    elif fmt == AudioExportFormat.FLAC:
        sf.write(str(output_path), audio, sample_rate, format="FLAC")
    elif fmt == AudioExportFormat.WAV_16:
        sf.write(str(output_path), audio, sample_rate, subtype="PCM_16")
    elif fmt == AudioExportFormat.WAV_24:
        sf.write(str(output_path), audio, sample_rate, subtype="PCM_24")
    else:
        sf.write(str(output_path), audio, sample_rate, subtype="FLOAT")


@final
class StemMixerEngine:
    """Thread-safe sample-accurate multi-stem mixer with click-free A/B switching & Solo/Mute routing."""

    def __init__(self, request: MixerSessionRequest, *, ram_budget_bytes: int = _MAX_RAM_BUFFER_BYTES) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._temp_dir: Path | None = None
        self._channels: list[_TrackChannelState] = []
        self._sample_rate: int = 44100
        self._total_frames: int = 0
        self._cursor: int = 0
        self._playing: bool = False
        self._ab_mode: AbMode = "mix"
        self._level_match: bool = True
        self._attenuation_factor: float = float(request.attenuation_factor)
        self._master_gain: float = 1.0
        self._loop_enabled: bool = False
        self._loop_start: int = 0
        self._loop_end: int = 0
        self._clipped: bool = False
        self._last_track_peaks: dict[str, float] = {}
        self._last_master_l: float = 0.0
        self._last_master_r: float = 0.0
        self._prev_weights: dict[str, float] = {}
        self._waveform_peaks: tuple[float, ...] = ()

        self._load_request(request, ram_budget_bytes=ram_budget_bytes)

    def _load_request(self, request: MixerSessionRequest, *, ram_budget_bytes: int) -> None:
        decoded: list[tuple[TrackSource, NDArray[np.float32], int]] = []
        target_sr = int(request.preferred_sample_rate or 0)
        for spec in request.tracks:
            if spec.kind == "residual":
                continue
            assert spec.path is not None
            arr, sr = decode_audio_file(Path(spec.path))
            decoded.append((spec, arr, sr))
            if target_sr <= 0:
                target_sr = sr
        if not decoded:
            raise ValueError("No decodable tracks provided to StemMixerEngine")

        aligned: list[tuple[TrackSource, NDArray[np.float32]]] = []
        max_len = 0
        for spec, arr, sr in decoded:
            res = resample_stereo(arr, sr, target_sr)
            max_len = max(max_len, int(res.shape[0]))
            aligned.append((spec, res))

        self._sample_rate = target_sr
        self._total_frames = max_len
        self._loop_start = 0
        self._loop_end = max_len

        num_tracks = len(aligned) + (1 if any(t.kind == "residual" for t in request.tracks) else 0)
        est_bytes = num_tracks * max_len * 2 * 4
        use_mmap = est_bytes > max(1, ram_budget_bytes)
        if use_mmap:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="bsr-mixer-"))

        def _store_track(idx: int, arr: NDArray[np.float32]) -> NDArray[np.float32]:
            if int(arr.shape[0]) < max_len:
                padded = np.zeros((max_len, 2), dtype=np.float32)
                padded[: arr.shape[0]] = arr
                arr = padded
            elif int(arr.shape[0]) > max_len:
                arr = arr[:max_len]
            if self._temp_dir is None:
                return np.ascontiguousarray(arr, dtype=np.float32)
            mm_path = self._temp_dir / f"track_{idx}.f32"
            mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(max_len, 2))
            mm[:] = arr
            mm.flush()
            return mm

        stem_sum = np.zeros((max_len, 2), dtype=np.float32)
        orig_data: NDArray[np.float32] | None = None
        by_id: dict[str, _TrackChannelState] = {}
        for idx, (spec, arr) in enumerate(aligned):
            stored = _store_track(idx, arr)
            by_id[spec.track_id] = _TrackChannelState(spec=spec, data=stored)
            if spec.kind == "original":
                orig_data = stored
            elif spec.kind == "stem":
                stem_sum += stored[:max_len]

        for idx, spec in enumerate(request.tracks):
            if spec.kind == "residual":
                base = orig_data if orig_data is not None else np.zeros((max_len, 2), dtype=np.float32)
                res_arr = np.ascontiguousarray(base - stem_sum, dtype=np.float32)
                stored = _store_track(100 + idx, res_arr)
                self._channels.append(_TrackChannelState(spec=spec, data=stored))
            else:
                self._channels.append(by_id[spec.track_id])

        # Fall back to mix mode automatically if no Original track was supplied.
        if not any(ch.spec.kind == "original" for ch in self._channels):
            self._ab_mode = "mix"

        ref_wave = orig_data if orig_data is not None else (self._channels[0].data if self._channels else stem_sum)
        self._waveform_peaks = compute_waveform_peaks(ref_wave)
        self._last_track_peaks = {ch.spec.track_id: 0.0 for ch in self._channels}
        self._prev_weights = self._compute_weights_locked()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def duration_sec(self) -> float:
        return float(self._total_frames) / float(self._sample_rate) if self._sample_rate > 0 else 0.0

    @property
    def waveform_peaks(self) -> tuple[float, ...]:
        return self._waveform_peaks

    def tracks(self) -> tuple[TrackSource, ...]:
        with self._lock:
            return tuple(ch.spec for ch in self._channels)

    def has_original(self) -> bool:
        with self._lock:
            return any(ch.spec.kind == "original" for ch in self._channels)

    def _compute_weights_locked(self) -> dict[str, float]:
        weights: dict[str, float] = {ch.spec.track_id: 0.0 for ch in self._channels}
        has_orig = any(ch.spec.kind == "original" for ch in self._channels)
        if self._ab_mode == "original" and has_orig:
            orig_scale = min(1.0, self._attenuation_factor) if self._level_match else 1.0
            for ch in self._channels:
                if ch.spec.kind == "original":
                    weights[ch.spec.track_id] = ch.spec.gain * orig_scale
            return weights

        non_orig = [ch for ch in self._channels if ch.spec.kind != "original"]
        any_solo = any(ch.spec.solo for ch in non_orig)
        # attenuation_factor > 1 means the processed side is louder than the original (e.g. a master):
        # level-match by turning the processed side down instead of boosting the original into clipping.
        mix_scale = 1.0 / self._attenuation_factor if self._level_match and has_orig and self._attenuation_factor > 1.0 else 1.0
        for ch in non_orig:
            if ch.spec.mute:
                continue
            if any_solo and not ch.spec.solo:
                continue
            weights[ch.spec.track_id] = ch.spec.gain * mix_scale
        return weights

    def set_playing(self, playing: bool) -> None:
        with self._lock:
            if playing and self._cursor >= self._total_frames:
                self._cursor = self._loop_start if self._loop_enabled else 0
            self._playing = bool(playing)

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._cursor = self._loop_start if self._loop_enabled else 0
            self._last_master_l = 0.0
            self._last_master_r = 0.0
            self._last_track_peaks = {ch.spec.track_id: 0.0 for ch in self._channels}

    def seek(self, sec: float) -> float:
        with self._lock:
            frame = round(max(0.0, float(sec)) * self._sample_rate)
            self._cursor = max(0, min(self._total_frames, frame))
            return float(self._cursor) / float(self._sample_rate)

    def set_ab_mode(self, mode: AbMode) -> None:
        with self._lock:
            if mode == "original" and not any(ch.spec.kind == "original" for ch in self._channels):
                return
            self._ab_mode = mode

    def set_level_match(self, enabled: bool) -> None:
        with self._lock:
            self._level_match = bool(enabled)

    def set_master_gain(self, gain: float) -> None:
        with self._lock:
            self._master_gain = max(0.0, min(1.0, float(gain)))

    def set_track(self, track_id: str, *, gain: float | None = None, mute: bool | None = None, solo: bool | None = None) -> None:
        with self._lock:
            for ch in self._channels:
                if ch.spec.track_id == track_id:
                    new_gain = ch.spec.gain if gain is None else max(MIN_TRACK_GAIN, min(MAX_TRACK_GAIN, float(gain)))
                    new_mute = ch.spec.mute if mute is None else bool(mute)
                    new_solo = ch.spec.solo if solo is None else bool(solo)
                    ch.spec = replace(ch.spec, gain=new_gain, mute=new_mute, solo=new_solo)
                    break

    def set_loop(self, enabled: bool, start_sec: float | None = None, end_sec: float | None = None) -> None:
        with self._lock:
            self._loop_enabled = bool(enabled)
            s = self._loop_start if start_sec is None else round(max(0.0, float(start_sec)) * self._sample_rate)
            e = self._loop_end if end_sec is None else round(max(0.0, float(end_sec)) * self._sample_rate)
            s = max(0, min(max(0, self._total_frames - 1), s))
            e = max(s + min(self._total_frames, max(1, int(0.05 * self._sample_rate))), min(self._total_frames, e))
            self._loop_start = s
            self._loop_end = min(self._total_frames, e)
            if self._loop_enabled and (self._cursor < self._loop_start or self._cursor >= self._loop_end):
                self._cursor = self._loop_start

    def _mix_slice(
        self,
        start: int,
        end: int,
        target_weights: dict[str, float],
        prev_weights: dict[str, float],
        fade_frames: int,
        master: float,
    ) -> tuple[NDArray[np.float32], dict[str, float]]:
        count = max(0, end - start)
        if count == 0:
            return np.zeros((0, 2), dtype=np.float32), {}
        out = np.zeros((count, 2), dtype=np.float32)
        peaks: dict[str, float] = {}
        ramp_len = min(count, fade_frames) if any(abs(target_weights.get(k, 0.0) - prev_weights.get(k, 0.0)) > 1e-4 for k in target_weights) else 0
        for ch in self._channels:
            tid = ch.spec.track_id
            w0 = prev_weights.get(tid, 0.0)
            w1 = target_weights.get(tid, 0.0)
            if w0 == 0.0 and w1 == 0.0:
                peaks[tid] = 0.0
                continue
            seg = np.asarray(ch.data[start:end], dtype=np.float32)
            if ramp_len > 0 and abs(w1 - w0) > 1e-4:
                ramp = np.linspace(w0, w1, ramp_len, dtype=np.float32)[:, np.newaxis]
                contrib = np.empty_like(seg)
                contrib[:ramp_len] = seg[:ramp_len] * ramp
                if ramp_len < count:
                    contrib[ramp_len:] = seg[ramp_len:] * np.float32(w1)
            else:
                contrib = seg * np.float32(w1)
            peaks[tid] = float(np.max(np.abs(contrib))) if contrib.size > 0 else 0.0
            out += contrib
        if master != 1.0:
            out *= np.float32(master)
        return out, peaks

    def render_block(self, n_frames: int) -> tuple[NDArray[np.float32], bool]:
        """Renders next n_frames stereo float32 block and advances playback cursor; returns (audio, eof)."""
        n = max(1, int(n_frames))
        with self._lock:
            if not self._playing or self._total_frames <= 0:
                self._last_master_l = 0.0
                self._last_master_r = 0.0
                self._last_track_peaks = {ch.spec.track_id: 0.0 for ch in self._channels}
                return np.zeros((n, 2), dtype=np.float32), False

            target_weights = self._compute_weights_locked()
            prev_weights = self._prev_weights
            master = self._master_gain
            fade_len = max(16, int(self._sample_rate * _CROSSFADE_SEC))

            rendered = np.zeros((n, 2), dtype=np.float32)
            filled = 0
            eof = False
            combined_peaks: dict[str, float] = {ch.spec.track_id: 0.0 for ch in self._channels}

            while filled < n:
                limit = self._loop_end if self._loop_enabled else self._total_frames
                avail = max(0, limit - self._cursor)
                if avail == 0:
                    if self._loop_enabled and self._loop_end > self._loop_start:
                        self._cursor = self._loop_start
                        continue
                    self._playing = False
                    eof = True
                    break
                take = min(n - filled, avail)
                chunk, chunk_peaks = self._mix_slice(
                    self._cursor,
                    self._cursor + take,
                    target_weights,
                    prev_weights if filled == 0 else target_weights,
                    fade_len if filled == 0 else 0,
                    master,
                )
                rendered[filled : filled + take] = chunk
                for k, v in chunk_peaks.items():
                    if v > combined_peaks[k]:
                        combined_peaks[k] = v
                self._cursor += take
                filled += take
                prev_weights = target_weights

            self._prev_weights = dict(target_weights)
            raw_peak = float(np.max(np.abs(rendered))) if rendered.size > 0 else 0.0
            self._clipped = raw_peak > 1.0
            if self._clipped:
                rendered = np.clip(rendered, -1.0, 1.0)

            self._last_track_peaks = combined_peaks
            self._last_master_l = float(np.max(np.abs(rendered[:, 0]))) if rendered.size > 0 else 0.0
            self._last_master_r = float(np.max(np.abs(rendered[:, 1]))) if rendered.size > 0 else 0.0
            return rendered, eof

    def render_custom_mix_to_file(self, output_path: Path, fmt: AudioExportFormat) -> tuple[float, float]:
        """Offline renders the entire track with current non-original stem gains/solo/mute + master gain.

        Returns (peak_before_clip_guard, attenuation_applied).
        """
        with self._lock:
            n = self._total_frames
            sr = self._sample_rate
            master = self._master_gain
            saved_ab, saved_lm = self._ab_mode, self._level_match
            # Level match is a listening aid only: the exported file keeps the processed side's real level.
            self._ab_mode, self._level_match = "mix", False
            weights = self._compute_weights_locked()
            self._ab_mode, self._level_match = saved_ab, saved_lm
            channels = [(ch.data, weights.get(ch.spec.track_id, 0.0)) for ch in self._channels]

        mix = np.zeros((n, 2), dtype=np.float32)
        chunk_frames = 262144
        for start in range(0, n, chunk_frames):
            end = min(n, start + chunk_frames)
            acc = np.zeros((end - start, 2), dtype=np.float32)
            for data, w in channels:
                if w == 0.0:
                    continue
                acc += np.asarray(data[start:end], dtype=np.float32) * np.float32(w)
            if master != 1.0:
                acc *= np.float32(master)
            mix[start:end] = acc

        peak = float(np.max(np.abs(mix))) if mix.size > 0 else 0.0
        atten = 1.0
        if peak > 1.0:
            atten = 0.99 / peak
            mix *= np.float32(atten)
        encode_audio_file(mix, sr, output_path, fmt)
        return peak, atten

    def snapshot_telemetry(self) -> dict[str, object]:
        with self._lock:
            return {
                "position_sec": float(self._cursor) / float(self._sample_rate) if self._sample_rate > 0 else 0.0,
                "duration_sec": self.duration_sec,
                "playing": self._playing,
                "ab_mode": self._ab_mode,
                "level_match": self._level_match,
                "master_gain": self._master_gain,
                "track_peaks": dict(self._last_track_peaks),
                "master_peak_l": self._last_master_l,
                "master_peak_r": self._last_master_r,
                "clipped": self._clipped,
            }

    def close(self) -> None:
        with self._lock:
            self._playing = False
            for ch in self._channels:
                if isinstance(ch.data, np.memmap):
                    with contextlib.suppress(Exception):
                        del ch.data
            self._channels.clear()
            temp_dir = self._temp_dir
            self._temp_dir = None
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
