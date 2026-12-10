"""Thin-GUI-safe subprocess bridge and CLI entrypoint for AI Audio Lab."""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from app.audio_lab.contracts import AudioAnalysisReport, DspStepSpec
from app.core.logging import get_logger
from app.core.paths import get_python_exe, get_src_dir, is_usable_external_python
from app.inference.process_control import ChildProcessHandle, spawn_contained_child
from app.inference.protocol import AudioExportFormat

logger = get_logger(__name__)


class AudioLabSubprocessError(RuntimeError):
    """Structured error raised when external audio_lab execution fails or is cancelled."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code: str = code


@dataclass(frozen=True, slots=True)
class DspSubprocessResult:
    output_path: Path
    sample_rate: int
    duration_sec: float
    peak_dbfs: float
    true_peak_dbtp: float
    integrated_lufs: float
    steps_applied: int
    input_integrated_lufs: float = -120.0


def _resolve_runtime(python_exe: Path | None, src_dir: Path | None) -> tuple[Path, Path]:
    py = python_exe if python_exe is not None else get_python_exe()
    src = src_dir if src_dir is not None else get_src_dir()
    if not is_usable_external_python(py):
        raise AudioLabSubprocessError(
            "RUNTIME_UNAVAILABLE",
            f"External Python runtime not available: {py}",
        )
    return py, src


def _run_json_subprocess(
    mode: str,
    payload: dict[str, object],
    *,
    python_exe: Path | None = None,
    src_dir: Path | None = None,
    timeout_sec: float = 180.0,
    cancel_event: threading.Event | None = None,
) -> dict[str, object]:
    py, src = _resolve_runtime(python_exe, src_dir)
    import os

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(src)

    proc: ChildProcessHandle = spawn_contained_child(
        [str(py), "-m", "app.audio_lab.runner", mode],
        cwd=src.parent,
        env=env,
    )

    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _drain(stream: object, target: list[str]) -> None:
        if stream is None:
            return
        read_fn = getattr(stream, "read", None)
        if not callable(read_fn):
            return
        with contextlib.suppress(Exception):
            target.append(str(read_fn()))

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    try:
        if proc.stdin is not None:
            _ = proc.stdin.write(json.dumps(payload))
            proc.stdin.flush()
            proc.stdin.close()

        deadline = time.monotonic() + max(5.0, float(timeout_sec))
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.kill_tree()
                raise AudioLabSubprocessError("CANCELLED", "Audio Lab operation cancelled")
            if time.monotonic() > deadline:
                proc.kill_tree()
                raise AudioLabSubprocessError("TIMEOUT", f"Audio Lab {mode} timed out after {timeout_sec:.0f}s")
            time.sleep(0.05)

        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        exit_code = proc.poll()
        raw_stdout = "".join(out_chunks).strip()
        raw_stderr = "".join(err_chunks).strip()
    finally:
        proc.close()

    if exit_code != 0 and not raw_stdout:
        raise AudioLabSubprocessError(
            "SUBPROCESS_FAILED",
            f"Audio Lab {mode} exited with {exit_code}: {raw_stderr or 'no stderr'}",
        )

    lines = [line.strip() for line in raw_stdout.splitlines() if line.strip()]
    if not lines:
        raise AudioLabSubprocessError("SUBPROCESS_FAILED", f"Audio Lab {mode} produced empty output")
    try:
        parsed = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise AudioLabSubprocessError("SUBPROCESS_FAILED", f"Invalid JSON from Audio Lab: {exc}") from exc
    if not isinstance(parsed, dict):
        raise AudioLabSubprocessError("SUBPROCESS_FAILED", "Audio Lab response must be a JSON object")

    resp = cast(dict[str, object], parsed)
    if not bool(resp.get("ok")):
        code = str(resp.get("code", "SUBPROCESS_FAILED"))
        err_msg = str(resp.get("error", raw_stderr or "Unknown Audio Lab error"))
        raise AudioLabSubprocessError(code, err_msg)
    return resp


def run_analyze_subprocess(
    file_path: Path,
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    python_exe: Path | None = None,
    src_dir: Path | None = None,
    timeout_sec: float = 180.0,
    cancel_event: threading.Event | None = None,
) -> AudioAnalysisReport:
    """Analyzes ``file_path`` inside external Python runtime and returns AudioAnalysisReport."""
    payload: dict[str, object] = {
        "file_path": str(file_path.resolve()),
        "force": bool(force),
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
    }
    resp = _run_json_subprocess(
        "analyze",
        payload,
        python_exe=python_exe,
        src_dir=src_dir,
        timeout_sec=timeout_sec,
        cancel_event=cancel_event,
    )
    return AudioAnalysisReport.from_dict(resp.get("report"))


def run_dsp_subprocess(
    input_path: Path,
    steps: Sequence[DspStepSpec],
    output_path: Path,
    *,
    export_format: AudioExportFormat = AudioExportFormat.WAV_24,
    python_exe: Path | None = None,
    src_dir: Path | None = None,
    timeout_sec: float = 240.0,
    cancel_event: threading.Event | None = None,
) -> DspSubprocessResult:
    """Runs CPU DSP steps on ``input_path`` inside external Python runtime."""
    payload: dict[str, object] = {
        "input_path": str(input_path.resolve()),
        "output_path": str(output_path),
        "export_format": export_format.value,
        "steps": [step.to_dict() for step in steps],
    }
    resp = _run_json_subprocess(
        "dsp",
        payload,
        python_exe=python_exe,
        src_dir=src_dir,
        timeout_sec=timeout_sec,
        cancel_event=cancel_event,
    )
    return _result_from_dict(resp.get("result"))


def _result_from_dict(raw_res: object) -> DspSubprocessResult:
    if not isinstance(raw_res, dict):
        raise AudioLabSubprocessError("SUBPROCESS_FAILED", "Missing result payload from DSP runner")
    res = cast(dict[str, object], raw_res)
    return DspSubprocessResult(
        output_path=Path(str(res["output_path"])),
        sample_rate=int(cast(int, res["sample_rate"])),
        duration_sec=float(cast(float | int, res["duration_sec"])),
        peak_dbfs=float(cast(float | int, res["peak_dbfs"])),
        true_peak_dbtp=float(cast(float | int, res["true_peak_dbtp"])),
        integrated_lufs=float(cast(float | int, res["integrated_lufs"])),
        steps_applied=int(cast(int, res["steps_applied"])),
        input_integrated_lufs=float(cast(float | int, res.get("input_integrated_lufs", -120.0))),
    )


@dataclass(frozen=True, slots=True)
class StemMasterSubprocessResult:
    master: DspSubprocessResult
    processed_stems: dict[str, Path]


def run_stem_master_subprocess(
    stems: dict[str, Path],
    stem_steps: dict[str, Sequence[DspStepSpec]],
    bus_steps: Sequence[DspStepSpec],
    output_path: Path,
    *,
    export_format: AudioExportFormat = AudioExportFormat.WAV_24,
    processed_dir: Path | None = None,
    original_path: Path | None = None,
    python_exe: Path | None = None,
    src_dir: Path | None = None,
    timeout_sec: float = 900.0,
    cancel_event: threading.Event | None = None,
) -> StemMasterSubprocessResult:
    """Runs stem-aware mastering (per-stem chains + master bus) inside the external runtime."""
    payload: dict[str, object] = {
        "stems": {k: str(v.resolve()) for k, v in stems.items()},
        "stem_steps": {k: [s.to_dict() for s in v] for k, v in stem_steps.items()},
        "bus_steps": [s.to_dict() for s in bus_steps],
        "output_path": str(output_path),
        "processed_dir": str(processed_dir) if processed_dir is not None else None,
        "original_path": str(original_path) if original_path is not None else None,
        "export_format": export_format.value,
    }
    resp = _run_json_subprocess(
        "stem_master",
        payload,
        python_exe=python_exe,
        src_dir=src_dir,
        timeout_sec=timeout_sec,
        cancel_event=cancel_event,
    )
    raw_proc = resp.get("processed_stems", {})
    proc = {str(k): Path(str(v)) for k, v in cast(dict[str, object], raw_proc).items()} if isinstance(raw_proc, dict) else {}
    return StemMasterSubprocessResult(master=_result_from_dict(resp.get("result")), processed_stems=proc)


def _cli_analyze(req: dict[str, object]) -> dict[str, object]:
    from app.audio_lab.analyzer import analyze_audio_file
    from app.audio_lab.contracts import AnalysisCache

    cache_dir_raw = req.get("cache_dir")
    cache = AnalysisCache(Path(str(cache_dir_raw))) if isinstance(cache_dir_raw, str) and cache_dir_raw else AnalysisCache()
    report = analyze_audio_file(
        Path(str(req["file_path"])),
        cache=cache,
        force=bool(req.get("force", False)),
    )
    return {"ok": True, "report": report.to_dict()}


def _cli_dsp(req: dict[str, object]) -> dict[str, object]:
    from app.audio_lab.dsp import run_dsp_pipeline

    raw_steps = req.get("steps")
    if not isinstance(raw_steps, list):
        raise ValueError("steps must be a list")
    steps = [DspStepSpec.from_dict(item) for item in cast(list[object], raw_steps)]
    fmt_raw = req.get("export_format", AudioExportFormat.WAV_24.value)
    fmt = AudioExportFormat(str(fmt_raw))
    result = run_dsp_pipeline(
        Path(str(req["input_path"])),
        steps,
        Path(str(req["output_path"])),
        export_format=fmt,
    )
    return {
        "ok": True,
        "result": {
            "output_path": str(result.output_path),
            "sample_rate": result.sample_rate,
            "duration_sec": result.duration_sec,
            "peak_dbfs": result.peak_dbfs,
            "true_peak_dbtp": result.true_peak_dbtp,
            "integrated_lufs": result.integrated_lufs,
            "steps_applied": result.steps_applied,
            "input_integrated_lufs": result.input_integrated_lufs,
        },
    }


def _cli_stem_master(req: dict[str, object]) -> dict[str, object]:
    from app.audio_lab.dsp import run_stem_master_pipeline

    stems_raw = req.get("stems")
    steps_raw = req.get("stem_steps")
    bus_raw = req.get("bus_steps")
    if not isinstance(stems_raw, dict) or not isinstance(steps_raw, dict) or not isinstance(bus_raw, list):
        raise ValueError("stems / stem_steps / bus_steps payload is malformed")
    stems = {str(k): Path(str(v)) for k, v in cast(dict[str, object], stems_raw).items()}
    stem_steps = {
        str(k): [DspStepSpec.from_dict(item) for item in cast(list[object], v)]
        for k, v in cast(dict[str, object], steps_raw).items()
        if isinstance(v, list)
    }
    bus = [DspStepSpec.from_dict(item) for item in cast(list[object], bus_raw)]
    proc_raw = req.get("processed_dir")
    orig_raw = req.get("original_path")
    res = run_stem_master_pipeline(
        stems,
        stem_steps,
        bus,
        Path(str(req["output_path"])),
        export_format=AudioExportFormat(str(req.get("export_format", AudioExportFormat.WAV_24.value))),
        processed_dir=Path(proc_raw) if isinstance(proc_raw, str) and proc_raw else None,
        original_path=Path(orig_raw) if isinstance(orig_raw, str) and orig_raw else None,
    )
    m = res.master
    return {
        "ok": True,
        "result": {
            "output_path": str(m.output_path),
            "sample_rate": m.sample_rate,
            "duration_sec": m.duration_sec,
            "peak_dbfs": m.peak_dbfs,
            "true_peak_dbtp": m.true_peak_dbtp,
            "integrated_lufs": m.integrated_lufs,
            "steps_applied": m.steps_applied,
            "input_integrated_lufs": m.input_integrated_lufs,
        },
        "processed_stems": {k: str(v) for k, v in res.processed_stems.items()},
    }


_CLI_MODES = {"analyze": _cli_analyze, "dsp": _cli_dsp, "stem_master": _cli_stem_master}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(argv) if argv is not None else sys.argv[1:]
    if not args or args[0] not in _CLI_MODES:
        print(json.dumps({"ok": False, "code": "INVALID_ARGS", "error": "Usage: runner.py <analyze|dsp|stem_master>"}))
        return 2
    mode = args[0]
    try:
        raw_in = sys.stdin.read()
        req = json.loads(raw_in)
        if not isinstance(req, dict):
            raise ValueError("Input JSON must be an object")
        req_dict = cast(dict[str, object], req)
        response = _CLI_MODES[mode](req_dict)
        print(json.dumps(response), flush=True)
        return 0
    except Exception as exc:
        code = str(getattr(exc, "code", "AUDIO_LAB_ERROR"))
        print(json.dumps({"ok": False, "code": code, "error": str(exc)}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
