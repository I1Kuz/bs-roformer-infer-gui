"""Thin-GUI-safe contracts and persistent cache for AI Audio Lab analysis and DSP steps."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast, final

from app.core.logging import get_logger
from app.core.paths import get_app_data_dir
from app.core.validation import (
    ContractValidationError,
    reject_unknown_keys,
    require_dict,
    require_float,
    require_int,
    require_str,
)
from app.inference.contracts import InputFingerprint, sha256_canonical_json

logger = get_logger(__name__)

ANALYSIS_VERSION = 1
DSP_SCHEMA_VERSION = 1

DspOp = Literal["trim_silence", "loudness_normalize", "highpass", "noise_gate"]
DSP_OPERATIONS: tuple[DspOp, ...] = ("trim_silence", "loudness_normalize", "highpass", "noise_gate")


@dataclass(frozen=True, slots=True)
class AudioAnalysisReport:
    """Versioned acoustic & musical metrics extracted from an audio file inside external runtime."""

    analysis_version: int
    file_path: str
    input_fingerprint: InputFingerprint
    duration_sec: float
    sample_rate: int
    channels: int
    integrated_lufs: float
    short_term_max_lufs: float
    lra_lu: float
    rms_dbfs: float
    sample_peak_dbfs: float
    true_peak_dbtp: float
    clipped_samples: int
    dc_offset: float
    bpm: float
    bpm_confidence: float
    musical_key: str
    camelot_key: str
    key_confidence: float
    leading_silence_sec: float
    trailing_silence_sec: float
    silence_spans: tuple[tuple[float, float], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.analysis_version != ANALYSIS_VERSION:
            raise ContractValidationError(
                "UNSUPPORTED_SCHEMA_VERSION", f"Unsupported analysis_version={self.analysis_version}"
            )
        if self.sample_rate <= 0 or self.channels <= 0:
            raise ContractValidationError("INVALID_VALUE", "sample_rate and channels must be positive")
        for fname in (
            "duration_sec",
            "integrated_lufs",
            "short_term_max_lufs",
            "lra_lu",
            "rms_dbfs",
            "sample_peak_dbfs",
            "true_peak_dbtp",
            "dc_offset",
            "bpm",
            "bpm_confidence",
            "key_confidence",
            "leading_silence_sec",
            "trailing_silence_sec",
        ):
            val = float(getattr(self, fname))
            if not math.isfinite(val):
                raise ContractValidationError("INVALID_VALUE", f"AudioAnalysisReport.{fname} must be finite")

    def to_dict(self) -> dict[str, object]:
        return {
            "analysis_version": self.analysis_version,
            "file_path": self.file_path,
            "input_fingerprint": self.input_fingerprint.to_dict(),
            "duration_sec": float(self.duration_sec),
            "sample_rate": int(self.sample_rate),
            "channels": int(self.channels),
            "integrated_lufs": float(self.integrated_lufs),
            "short_term_max_lufs": float(self.short_term_max_lufs),
            "lra_lu": float(self.lra_lu),
            "rms_dbfs": float(self.rms_dbfs),
            "sample_peak_dbfs": float(self.sample_peak_dbfs),
            "true_peak_dbtp": float(self.true_peak_dbtp),
            "clipped_samples": int(self.clipped_samples),
            "dc_offset": float(self.dc_offset),
            "bpm": float(self.bpm),
            "bpm_confidence": float(self.bpm_confidence),
            "musical_key": self.musical_key,
            "camelot_key": self.camelot_key,
            "key_confidence": float(self.key_confidence),
            "leading_silence_sec": float(self.leading_silence_sec),
            "trailing_silence_sec": float(self.trailing_silence_sec),
            "silence_spans": [[float(a), float(b)] for a, b in self.silence_spans],
        }

    @classmethod
    def from_dict(cls, raw: object) -> AudioAnalysisReport:
        d = require_dict(raw, "AudioAnalysisReport")
        spans_raw = d.get("silence_spans", [])
        if not isinstance(spans_raw, list):
            raise ContractValidationError("INVALID_TYPE", "silence_spans must be a list")
        spans: list[tuple[float, float]] = []
        for item in cast(list[object], spans_raw):
            if not isinstance(item, (list, tuple)):
                raise ContractValidationError("INVALID_TYPE", "Each silence_span must be [start, end]")
            pair = cast(list[object] | tuple[object, ...], item)
            if len(pair) != 2:
                raise ContractValidationError("INVALID_TYPE", "Each silence_span must be [start, end]")
            spans.append((require_float(pair[0], "span.start"), require_float(pair[1], "span.end")))
        return cls(
            analysis_version=require_int(d.get("analysis_version"), "AudioAnalysisReport.analysis_version"),
            file_path=require_str(d.get("file_path"), "AudioAnalysisReport.file_path"),
            input_fingerprint=InputFingerprint.from_dict(d.get("input_fingerprint")),
            duration_sec=require_float(d.get("duration_sec"), "AudioAnalysisReport.duration_sec"),
            sample_rate=require_int(d.get("sample_rate"), "AudioAnalysisReport.sample_rate"),
            channels=require_int(d.get("channels"), "AudioAnalysisReport.channels"),
            integrated_lufs=require_float(d.get("integrated_lufs"), "AudioAnalysisReport.integrated_lufs"),
            short_term_max_lufs=require_float(d.get("short_term_max_lufs"), "AudioAnalysisReport.short_term_max_lufs"),
            lra_lu=require_float(d.get("lra_lu"), "AudioAnalysisReport.lra_lu"),
            rms_dbfs=require_float(d.get("rms_dbfs"), "AudioAnalysisReport.rms_dbfs"),
            sample_peak_dbfs=require_float(d.get("sample_peak_dbfs"), "AudioAnalysisReport.sample_peak_dbfs"),
            true_peak_dbtp=require_float(d.get("true_peak_dbtp"), "AudioAnalysisReport.true_peak_dbtp"),
            clipped_samples=require_int(d.get("clipped_samples"), "AudioAnalysisReport.clipped_samples"),
            dc_offset=require_float(d.get("dc_offset"), "AudioAnalysisReport.dc_offset"),
            bpm=require_float(d.get("bpm"), "AudioAnalysisReport.bpm"),
            bpm_confidence=require_float(d.get("bpm_confidence"), "AudioAnalysisReport.bpm_confidence"),
            musical_key=require_str(d.get("musical_key"), "AudioAnalysisReport.musical_key"),
            camelot_key=require_str(d.get("camelot_key"), "AudioAnalysisReport.camelot_key"),
            key_confidence=require_float(d.get("key_confidence"), "AudioAnalysisReport.key_confidence"),
            leading_silence_sec=require_float(d.get("leading_silence_sec"), "AudioAnalysisReport.leading_silence_sec"),
            trailing_silence_sec=require_float(d.get("trailing_silence_sec"), "AudioAnalysisReport.trailing_silence_sec"),
            silence_spans=tuple(spans),
        )


def analysis_warning_codes(report: AudioAnalysisReport) -> list[str]:
    """Returns deterministic diagnostic warning keys for an AudioAnalysisReport."""
    codes: list[str] = []
    if report.clipped_samples > 0 or report.true_peak_dbtp > -0.1:
        codes.append("clipping")
    if abs(report.dc_offset) >= 0.005:
        codes.append("dc_offset")
    if report.leading_silence_sec >= 0.4 or report.trailing_silence_sec >= 0.4:
        codes.append("edge_silence")
    return codes


def _validate_dsp_params(op: DspOp, raw: Mapping[str, object]) -> MappingProxyType[str, int | float | bool | str]:
    clean: dict[str, int | float | bool | str] = {}
    if op == "trim_silence":
        reject_unknown_keys(raw, frozenset({"threshold_db", "pad_ms", "fade_ms", "mode"}), "trim_silence")
        thresh = require_float(raw.get("threshold_db", -50.0), "trim_silence.threshold_db")
        if thresh < -90.0 or thresh > -5.0:
            raise ContractValidationError("INVALID_VALUE", "trim_silence.threshold_db must be in [-90, -5]")
        pad_ms = require_float(raw.get("pad_ms", 50.0), "trim_silence.pad_ms")
        fade_ms = require_float(raw.get("fade_ms", 15.0), "trim_silence.fade_ms")
        mode = require_str(raw.get("mode", "both"), "trim_silence.mode")
        if pad_ms < 0.0 or pad_ms > 5000.0 or fade_ms < 0.0 or fade_ms > 1000.0:
            raise ContractValidationError("INVALID_VALUE", "trim_silence pad_ms/fade_ms out of range")
        if mode not in ("both", "leading", "trailing"):
            raise ContractValidationError("INVALID_VALUE", f"Invalid trim mode: {mode!r}")
        clean = {"threshold_db": thresh, "pad_ms": pad_ms, "fade_ms": fade_ms, "mode": mode}
    elif op == "loudness_normalize":
        reject_unknown_keys(raw, frozenset({"target_lufs", "true_peak_ceiling_dbtp"}), "loudness_normalize")
        target = require_float(raw.get("target_lufs", -14.0), "loudness_normalize.target_lufs")
        ceil = require_float(raw.get("true_peak_ceiling_dbtp", -1.0), "loudness_normalize.true_peak_ceiling_dbtp")
        if target < -36.0 or target > -3.0 or ceil < -12.0 or ceil > 0.0:
            raise ContractValidationError("INVALID_VALUE", "loudness_normalize target_lufs/ceiling out of range")
        clean = {"target_lufs": target, "true_peak_ceiling_dbtp": ceil}
    elif op == "highpass":
        reject_unknown_keys(raw, frozenset({"cutoff_hz", "remove_dc"}), "highpass")
        cutoff = require_float(raw.get("cutoff_hz", 30.0), "highpass.cutoff_hz")
        if cutoff < 10.0 or cutoff > 500.0:
            raise ContractValidationError("INVALID_VALUE", "highpass.cutoff_hz must be in [10, 500]")
        clean = {"cutoff_hz": cutoff, "remove_dc": bool(raw.get("remove_dc", True))}
    elif op == "noise_gate":
        reject_unknown_keys(raw, frozenset({"threshold_db", "range_db", "attack_ms", "release_ms"}), "noise_gate")
        thresh = require_float(raw.get("threshold_db", -45.0), "noise_gate.threshold_db")
        rng = require_float(raw.get("range_db", -24.0), "noise_gate.range_db")
        att = require_float(raw.get("attack_ms", 5.0), "noise_gate.attack_ms")
        rel = require_float(raw.get("release_ms", 80.0), "noise_gate.release_ms")
        if thresh < -90.0 or thresh > -5.0 or rng < -80.0 or rng > 0.0 or att < 0.5 or att > 200.0 or rel < 5.0 or rel > 2000.0:
            raise ContractValidationError("INVALID_VALUE", "noise_gate parameters out of range")
        clean = {"threshold_db": thresh, "range_db": rng, "attack_ms": att, "release_ms": rel}
    return MappingProxyType(clean)


@dataclass(frozen=True, slots=True)
class DspStepSpec:
    """Validated specification of one CPU DSP operation."""

    operation: DspOp
    params: Mapping[str, int | float | bool | str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if self.operation not in DSP_OPERATIONS:
            raise ContractValidationError("INVALID_VALUE", f"Unsupported DSP operation: {self.operation!r}")
        validated = _validate_dsp_params(self.operation, self.params)
        object.__setattr__(self, "params", validated)

    def dsp_digest(self) -> str:
        return sha256_canonical_json({"v": DSP_SCHEMA_VERSION, "op": self.operation, "params": dict(self.params)})

    def to_dict(self) -> dict[str, object]:
        return {"operation": self.operation, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, raw: object) -> DspStepSpec:
        d = require_dict(raw, "DspStepSpec")
        reject_unknown_keys(d, frozenset({"operation", "params"}), "DspStepSpec")
        op_raw = require_str(d.get("operation"), "DspStepSpec.operation")
        if op_raw not in DSP_OPERATIONS:
            raise ContractValidationError("INVALID_VALUE", f"Unsupported DSP operation: {op_raw!r}")
        op = op_raw
        params_raw = d.get("params", {})
        if not isinstance(params_raw, Mapping):
            raise ContractValidationError("INVALID_TYPE", "DspStepSpec.params must be a mapping")
        validated = _validate_dsp_params(op, cast(Mapping[str, object], params_raw))
        return cls(operation=op, params=validated)


def compute_fast_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


@final
class AnalysisCache:
    """Tolerant disk cache for AudioAnalysisReport keyed by file SHA-256."""

    def __init__(self, cache_dir: Path | None = None, *, max_entries: int = 500) -> None:
        self.cache_dir: Path = cache_dir if cache_dir is not None else get_app_data_dir() / "analysis_cache"
        self.max_entries: int = max(10, int(max_entries))

    def _entry_path(self, sha256: str) -> Path:
        return self.cache_dir / f"{sha256[:24]}.json"

    def get(self, file_path: Path) -> AudioAnalysisReport | None:
        if not file_path.is_file() or not self.cache_dir.is_dir():
            return None
        try:
            size = int(file_path.stat().st_size)
            sha = compute_fast_sha256(file_path)
            entry = self._entry_path(sha)
            if not entry.is_file():
                return None
            report = AudioAnalysisReport.from_dict(json.loads(entry.read_text(encoding="utf-8")))
            if report.input_fingerprint.size_bytes != size or report.input_fingerprint.sha256 != sha:
                return None
            return report
        except Exception as exc:
            logger.debug("Ignoring stale/corrupt analysis cache for %s: %s", file_path, exc)
            return None

    def put(self, report: AudioAnalysisReport) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        entry = self._entry_path(report.input_fingerprint.sha256)
        tmp = entry.with_suffix(".json.tmp")
        _ = tmp.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp, entry)
        self._prune()

    def _prune(self) -> None:
        files = sorted(self.cache_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[self.max_entries :]:
            old.unlink(missing_ok=True)
