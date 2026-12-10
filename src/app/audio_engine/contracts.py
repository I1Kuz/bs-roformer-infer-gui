"""Thin-GUI-safe contracts for audio preview, A/B comparison, and multi-stem mixing."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

from app.core.validation import ContractValidationError, require_dict, require_float, require_int, require_str
from app.inference.contracts import ExportedFileInfo, JobResult, PublishManifest
from app.inference.job import Job
from app.inference.protocol import AudioExportFormat

TrackKind = Literal["original", "stem", "derived", "residual"]
AbMode = Literal["mix", "original"]

MAX_TRACK_GAIN = 1.5
MIN_TRACK_GAIN = 0.0
MIN_LOOP_SPAN_SEC = 0.1


@dataclass(frozen=True, slots=True)
class TrackSource:
    """One mixable channel loaded into a preview session."""

    track_id: str
    label: str
    kind: TrackKind
    path: str | None = None
    gain: float = 1.0
    mute: bool = False
    solo: bool = False

    def __post_init__(self) -> None:
        if not self.track_id.strip():
            raise ContractValidationError("INVALID_VALUE", "TrackSource.track_id must not be empty")
        if self.kind not in ("original", "stem", "derived", "residual"):
            raise ContractValidationError("INVALID_VALUE", f"Invalid TrackSource.kind: {self.kind!r}")
        if self.kind != "residual" and (self.path is None or not self.path.strip()):
            raise ContractValidationError("INVALID_VALUE", f"TrackSource {self.track_id!r} requires a file path")
        if not math.isfinite(self.gain) or self.gain < MIN_TRACK_GAIN or self.gain > MAX_TRACK_GAIN:
            raise ContractValidationError("INVALID_VALUE", f"Track gain must be within [{MIN_TRACK_GAIN}, {MAX_TRACK_GAIN}]")

    def to_dict(self) -> dict[str, object]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "kind": self.kind,
            "path": self.path,
            "gain": float(self.gain),
            "mute": bool(self.mute),
            "solo": bool(self.solo),
        }

    @classmethod
    def from_dict(cls, raw: object) -> TrackSource:
        d = require_dict(raw, "TrackSource")
        kind_raw = require_str(d.get("kind"), "TrackSource.kind")
        if kind_raw not in ("original", "stem", "derived", "residual"):
            raise ContractValidationError("INVALID_VALUE", f"Invalid TrackSource.kind: {kind_raw!r}")
        path_raw = d.get("path")
        path = None if path_raw is None else require_str(path_raw, "TrackSource.path", non_empty=False)
        return cls(
            track_id=require_str(d.get("track_id"), "TrackSource.track_id"),
            label=require_str(d.get("label"), "TrackSource.label"),
            kind=kind_raw,
            path=path,
            gain=require_float(d.get("gain", 1.0), "TrackSource.gain"),
            mute=bool(d.get("mute", False)),
            solo=bool(d.get("solo", False)),
        )


@dataclass(frozen=True, slots=True)
class MixerSessionRequest:
    """Parameters sent to load a separation result (or arbitrary track list) in the player."""

    title: str
    model_name: str
    tracks: tuple[TrackSource, ...]
    attenuation_factor: float = 1.0
    preferred_sample_rate: int | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.tracks:
            raise ContractValidationError("INVALID_VALUE", "MixerSessionRequest.tracks must not be empty")
        if not math.isfinite(self.attenuation_factor) or self.attenuation_factor <= 0.0:
            raise ContractValidationError("INVALID_VALUE", "attenuation_factor must be finite and > 0")
        ids = [t.track_id for t in self.tracks]
        if len(set(ids)) != len(ids):
            raise ContractValidationError("INVALID_VALUE", "Duplicate track_id in MixerSessionRequest")

    def to_dict(self) -> dict[str, object]:
        return {
            "title": self.title,
            "model_name": self.model_name,
            "tracks": [t.to_dict() for t in self.tracks],
            "attenuation_factor": float(self.attenuation_factor),
            "preferred_sample_rate": self.preferred_sample_rate,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, raw: object) -> MixerSessionRequest:
        d = require_dict(raw, "MixerSessionRequest")
        tracks_raw = d.get("tracks")
        if not isinstance(tracks_raw, list):
            raise ContractValidationError("INVALID_TYPE", "MixerSessionRequest.tracks must be a list")
        sr_raw = d.get("preferred_sample_rate")
        preferred_sr = None if sr_raw is None else require_int(sr_raw, "MixerSessionRequest.preferred_sample_rate")
        warn_raw = d.get("warnings", [])
        if not isinstance(warn_raw, list):
            raise ContractValidationError("INVALID_TYPE", "MixerSessionRequest.warnings must be a list")
        return cls(
            title=require_str(d.get("title"), "MixerSessionRequest.title", non_empty=False),
            model_name=require_str(d.get("model_name"), "MixerSessionRequest.model_name", non_empty=False),
            tracks=tuple(TrackSource.from_dict(x) for x in cast(list[object], tracks_raw)),
            attenuation_factor=require_float(d.get("attenuation_factor", 1.0), "MixerSessionRequest.attenuation_factor"),
            preferred_sample_rate=preferred_sr,
            warnings=tuple(require_str(w, "MixerSessionRequest.warnings[]", non_empty=False) for w in cast(list[object], warn_raw)),
        )


@dataclass(frozen=True, slots=True)
class MixerLoadedInfo:
    duration_sec: float
    sample_rate: int
    tracks: tuple[TrackSource, ...]
    waveform_peaks: tuple[float, ...]
    attenuation_factor: float
    backend_name: str
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class PlayerTelemetry:
    position_sec: float
    duration_sec: float
    playing: bool
    ab_mode: AbMode
    level_match: bool
    master_gain: float
    track_peaks: dict[str, float]
    master_peak_l: float
    master_peak_r: float
    clipped: bool


def _build_tracks_from_exports(
    *,
    original_path: Path | None,
    exported: tuple[ExportedFileInfo, ...],
) -> tuple[TrackSource, ...]:
    tracks: list[TrackSource] = []
    if original_path is not None and original_path.is_file():
        tracks.append(
            TrackSource(
                track_id="original",
                label="Original",
                kind="original",
                path=str(original_path),
                gain=1.0,
            )
        )
    stems = [f for f in exported if f.kind == "stem"]
    derived = [f for f in exported if f.kind == "derived"]
    for item in stems:
        if Path(item.path).is_file():
            tracks.append(
                TrackSource(
                    track_id=f"stem:{item.stem}",
                    label=item.stem,
                    kind="stem",
                    path=item.path,
                    gain=1.0,
                )
            )
    for item in derived:
        if Path(item.path).is_file():
            tracks.append(
                TrackSource(
                    track_id=f"derived:{item.stem}",
                    label=f"{item.stem} (derived)",
                    kind="derived",
                    path=item.path,
                    gain=1.0,
                    mute=len(stems) > 0,  # Derived instrumental starts muted when stems are already active to avoid doubling.
                )
            )
    # Single-stem separation without a saved derived output: compute virtual residual in-memory for quick A/B audition.
    if original_path is not None and original_path.is_file() and len(stems) == 1 and not derived:
        tracks.append(
            TrackSource(
                track_id="residual:complement",
                label="Residual (Orig - Stem)",
                kind="residual",
                path=None,
                gain=1.0,
                mute=True,
            )
        )
    return tuple(tracks)


def build_session_from_job(job: Job, *, model_display_name: str = "") -> MixerSessionRequest:
    """Builds a MixerSessionRequest from a finished Job (supporting both created_files and existing_files)."""
    if job.result is None:
        raise ContractValidationError("INVALID_VALUE", "Selected job has no completed result")
    res: JobResult = job.result
    exported = res.created_files if res.created_files else res.existing_files
    orig = Path(job.input_file) if job.input_file else None
    tracks = _build_tracks_from_exports(original_path=orig, exported=exported)
    if not tracks:
        raise ContractValidationError("MISSING_FILES", "No existing audio files found for selected job")
    title = Path(job.input_file).name if job.input_file else Path(res.output_dir).name
    model_name = model_display_name or (job.snapshot.model_spec_snapshot.name if job.snapshot else job.model_id)
    return MixerSessionRequest(
        title=title,
        model_name=model_name,
        tracks=tracks,
        attenuation_factor=res.attenuation_factor,
        preferred_sample_rate=res.export_sample_rate,
        warnings=res.warnings,
    )


def infer_export_format_from_path(target: Path) -> AudioExportFormat:
    """Infers custom-mix export codec from file extension (defaults to WAV 24-bit)."""
    suf = target.suffix.lower()
    if suf == ".flac":
        return AudioExportFormat.FLAC
    if suf == ".mp3":
        return AudioExportFormat.MP3_320
    return AudioExportFormat.WAV_24


def build_session_from_manifest(manifest_path: Path, *, original_override: Path | None = None) -> MixerSessionRequest:
    """Loads a MixerSessionRequest from a published manifest.json folder (for standalone folder inspection)."""
    raw: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = PublishManifest.from_dict(raw)
    orig = original_override if original_override is not None and original_override.is_file() else None
    tracks = _build_tracks_from_exports(original_path=orig, exported=manifest.created_files)
    if not tracks:
        raise ContractValidationError("MISSING_FILES", f"No existing audio files referenced in {manifest_path}")
    return MixerSessionRequest(
        title=manifest_path.parent.name,
        model_name=manifest.model_id,
        tracks=tracks,
        attenuation_factor=manifest.attenuation_factor,
        preferred_sample_rate=manifest.export_sample_rate,
        warnings=manifest.warnings,
    )
