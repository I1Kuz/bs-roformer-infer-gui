"""MS3: LAB mastering API (schema, auto-suggest, stem master, send-mix, add-on gating) + mock schema sync."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from app.audio_lab.contracts import ANALYSIS_VERSION, AudioAnalysisReport, DspStepSpec
from app.audio_lab.runner import DspSubprocessResult, StemMasterSubprocessResult
from app.inference.contracts import ExportedFileInfo, InputFingerprint, JobPhase, JobResult
from app.inference.job import Job
from app.inference.protocol import AudioExportFormat
from app.ui_core.controller import ControllerError
from app.ui_core.lab import level_match_factor
from app.webui.bridge import WebApi
from tests.test_webui_controller import MODEL_ID
from tests.test_webui_mixer_lab import _make_controller, _wait_until  # pyright: ignore[reportPrivateUsage]

ROOT = Path(__file__).resolve().parents[1]


def _report(path: Path, **over: object) -> AudioAnalysisReport:
    base: dict[str, Any] = {
        "analysis_version": ANALYSIS_VERSION,
        "file_path": str(path),
        "input_fingerprint": InputFingerprint(size_bytes=12, sha256="d" * 64),
        "duration_sec": 60.0,
        "sample_rate": 44100,
        "channels": 2,
        "integrated_lufs": -18.0,
        "short_term_max_lufs": -14.0,
        "lra_lu": 6.0,
        "rms_dbfs": -20.0,
        "sample_peak_dbfs": -0.5,
        "true_peak_dbtp": -0.4,
        "clipped_samples": 4,
        "dc_offset": 0.0,
        "bpm": 120.0,
        "bpm_confidence": 0.8,
        "musical_key": "C major",
        "camelot_key": "8B",
        "key_confidence": 0.7,
        "leading_silence_sec": 0.0,
        "trailing_silence_sec": 0.0,
        "crest_factor_db": 12.0,
        "plr_lu": 17.6,
        "stereo_correlation": 0.6,
        "stereo_width_ratio": 0.3,
        "band_levels_db": (-12.0, -6.0, -7.0, -6.0, -14.0, -26.0),
        "high_freq_rolloff_hz": 19800.0,
    }
    base.update(over)
    return AudioAnalysisReport(**base)


def _finished_job(tmp_path: Path, stems: Sequence[str]) -> Job:
    orig = tmp_path / "song.wav"
    _ = orig.write_bytes(b"RIFF0000WAVE")
    files: list[ExportedFileInfo] = []
    for name in stems:
        p = tmp_path / f"{name}.wav"
        _ = p.write_bytes(b"RIFF0000WAVE")
        files.append(ExportedFileInfo(name, "stem", str(p), "WAV 24-bit", 44100, 2, 1000, 0.8, 12))
    job = Job(id="jm", input_file=str(orig), output_dir=str(tmp_path), model_id=MODEL_ID)
    job.set_phase(JobPhase.FINISHED)
    job.result = JobResult(
        job_id="jm",
        status="Finished",
        output_dir=str(tmp_path),
        manifest_path=str(tmp_path / "manifest.json"),
        resolved_device="cpu",
        resolved_options={},
        source_sample_rate=44100,
        processing_sample_rate=44100,
        export_sample_rate=44100,
        attenuation_factor=1.0,
        skipped_existing=False,
        reused_from_job_id=None,
        created_files=tuple(files),
        existing_files=(),
        warnings=(),
    )
    return job


def test_level_match_factor() -> None:
    assert level_match_factor(-20.0, -14.0) == pytest.approx(10 ** (6 / 20), rel=1e-3)
    assert level_match_factor(-14.0, -20.0) == pytest.approx(10 ** (-6 / 20), rel=1e-3)
    assert level_match_factor(-120.0, -14.0) == 1.0
    assert level_match_factor(-60.0, -5.0) == 8.0


def test_schema_suggest_and_delivery_check(tmp_path: Path) -> None:
    ctl, _fq, _client, _events = _make_controller(tmp_path)
    try:
        schema = ctl.lab.dsp_schema()
        assert "true_peak_limiter" in schema["operations"]
        assert [p["id"] for p in schema["delivery_profiles"]] == ["streaming", "apple", "club", "broadcast"]
        st = ctl.lab.state()
        assert "reference_master" in st["dsp_operations"] and st["master_running"] is False

        with pytest.raises(ControllerError) as exc:
            _ = ctl.lab.suggest_mastering()
        assert exc.value.code == "NO_ANALYSIS"

        audio = tmp_path / "in.wav"
        _ = audio.write_bytes(b"RIFF0000WAVE")
        ctl.lab._analyze_fn = lambda p, **kw: _report(audio)  # pyright: ignore[reportPrivateUsage]
        _ = ctl.lab.analyze(str(audio))
        _wait_until(lambda: ctl.lab.state()["report"] is not None)

        sugg = ctl.lab.suggest_mastering("club")
        # De-limit model is not in this test catalog: skipped and reported, never sent to the chain.
        assert sugg["unavailable_steps"] == ["delimit"]
        assert all(s["kind"] == "dsp" for s in sugg["steps"])
        assert sugg["steps"][-1]["dsp"]["params"]["target_lufs"] == -9.5
        assert all(r["step_id"] != "delimit" for r in sugg["reasons"])
        with pytest.raises(ControllerError):
            _ = ctl.lab.suggest_mastering("vinyl")

        check = ctl.lab.validate_chain({"schema_version": 1, "id": "s", "name": "S", "steps": sugg["steps"]})
        assert check["valid"] is True

        assert ctl.lab.check_delivery("MP3 320kbps", -0.3)["lossy_headroom_warning"] is True
        assert ctl.lab.check_delivery("WAV 24-bit", -0.3)["lossy_headroom_warning"] is False
    finally:
        ctl.close()


def test_addon_steps_are_gated(tmp_path: Path) -> None:
    ctl, _fq, _client, _events = _make_controller(tmp_path)
    try:
        ready: set[str] = set()
        ctl.lab.set_addon_checker(lambda a: a in ready)
        step = {"kind": "dsp", "step_id": "m", "dsp": {"operation": "matchering_master", "params": {"reference_path": "r.wav"}}}
        check = ctl.lab.validate_chain({"schema_version": 1, "id": "a", "name": "A", "steps": [step]})
        assert check["valid"] is False and check["missing_addons"] == ["matchering"]

        audio = tmp_path / "in.wav"
        _ = audio.write_bytes(b"RIFF0000WAVE")
        with pytest.raises(ControllerError) as exc:
            _ = ctl.lab.run_quick_dsp(str(audio), [step["dsp"]], open_in_mixer=False)
        assert exc.value.code == "ADDON_NOT_INSTALLED"

        ready.add("matchering")
        check2 = ctl.lab.validate_chain({"schema_version": 1, "id": "a", "name": "A", "steps": [step]})
        assert check2["missing_addons"] == []
        assert check2["valid"] is False and any(e.startswith("FILE_NOT_FOUND") for e in check2["errors"])

        ref_step = {"operation": "reference_master", "params": {"reference_path": str(tmp_path / "nope.wav")}}
        with pytest.raises(ControllerError) as exc_ref:
            _ = ctl.lab.run_quick_dsp(str(audio), [ref_step], open_in_mixer=False)
        assert exc_ref.value.code == "FILE_NOT_FOUND"
        plugin_dir = tmp_path / "Plugin.vst3"
        plugin_dir.mkdir()
        assert ctl.lab.missing_step_files([DspStepSpec.from_dict({"operation": "vst3_fx", "params": {"plugin_path": str(plugin_dir)}})]) == []
    finally:
        ctl.close()


def test_quick_dsp_reports_level_match(tmp_path: Path) -> None:
    ctl, _fq, client, _events = _make_controller(tmp_path)
    try:
        audio = tmp_path / "in.wav"
        _ = audio.write_bytes(b"RIFF0000WAVE")

        def _fake_dsp(in_path: Path, steps: Sequence[DspStepSpec], out_path: Path, **_kw: Any) -> DspSubprocessResult:
            _ = out_path.write_bytes(b"RIFFDSP")
            return DspSubprocessResult(out_path, 44100, 60.0, -1.0, -1.0, -14.0, len(steps), input_integrated_lufs=-20.0)

        ctl.lab._dsp_fn = _fake_dsp  # pyright: ignore[reportPrivateUsage]
        out = ctl.lab.run_quick_dsp(
            str(audio),
            [{"operation": "true_peak_limiter", "params": {"ceiling_dbtp": -1.0, "target_lufs": -14.0}}],
            output_dir=str(tmp_path),
        )
        assert out["level_match_factor"] == pytest.approx(10 ** (6 / 20), rel=1e-3)
        _wait_until(lambda: client.last_request is not None)
        assert client.last_request is not None
        assert client.last_request.attenuation_factor == pytest.approx(out["level_match_factor"])
    finally:
        ctl.close()


def test_stem_master_job_runs_in_background_and_opens_mixer(tmp_path: Path) -> None:
    ctl, fq, client, events = _make_controller(tmp_path)
    try:
        ctl.settings.output_folder = str(tmp_path / "out")
        with pytest.raises(ControllerError) as exc:
            _ = ctl.lab.stem_master_job("nope")
        assert exc.value.code == "JOB_NOT_FOUND"

        fq.jobs.append(_finished_job(tmp_path, ["vocals"]))
        with pytest.raises(ControllerError) as exc2:
            _ = ctl.lab.stem_master_job("jm")
        assert exc2.value.code == "NOT_ENOUGH_STEMS"
        fq.jobs.clear()
        fq.jobs.append(_finished_job(tmp_path, ["vocals", "drums", "bass", "instrumental"]))

        gate = threading.Event()
        seen: dict[str, Any] = {}

        def _fake_stem_master(
            stems: dict[str, Path],
            stem_steps: dict[str, Sequence[DspStepSpec]],
            bus_steps: Sequence[DspStepSpec],
            output_path: Path,
            **kw: Any,
        ) -> StemMasterSubprocessResult:
            seen.update(stems=set(stems), families={k: [s.operation for s in v] for k, v in stem_steps.items()}, kw=kw)
            _ = gate.wait(3.0)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            _ = output_path.write_bytes(b"RIFFMASTER")
            res = DspSubprocessResult(output_path, 44100, 60.0, -1.0, -1.0, -14.0, 9, input_integrated_lufs=-17.0)
            return StemMasterSubprocessResult(master=res, processed_stems={})

        ctl.lab._stem_master_fn = _fake_stem_master  # pyright: ignore[reportPrivateUsage]
        out = ctl.lab.stem_master_job("jm", "streaming")
        assert out["output_path"].endswith("song__stem_master.wav")
        _wait_until(lambda: ctl.lab.state()["master_running"] is True)
        with pytest.raises(ControllerError) as busy:
            _ = ctl.lab.stem_master_job("jm")
        assert busy.value.code == "MASTER_BUSY"
        gate.set()
        _wait_until(lambda: ctl.lab.state()["last_master"] is not None)
        last = ctl.lab.state()["last_master"]
        assert last["integrated_lufs"] == -14.0 and last["input_integrated_lufs"] == -17.0
        assert seen["stems"] == {"vocals", "drums", "bass"}  # "instrumental" complement dropped
        assert "deesser" in seen["families"]["vocals"]
        assert seen["kw"]["original_path"] == tmp_path / "song.wav"
        _wait_until(lambda: client.last_request is not None)
        assert client.last_request is not None
        assert [t.track_id for t in client.last_request.tracks] == ["original", "master"]
        assert client.last_request.attenuation_factor == pytest.approx(10 ** (3 / 20), rel=1e-3)
        assert any(kind == "lab" for kind, _ in events)
    finally:
        ctl.close()


def test_send_mix_to_lab_exports_float_and_analyzes(tmp_path: Path) -> None:
    ctl, fq, client, _events = _make_controller(tmp_path)
    try:
        ctl.settings.output_folder = str(tmp_path / "out")
        fq.jobs.append(_finished_job(tmp_path, ["vocals", "drums"]))
        _ = ctl.mixer.open_job("jm")
        _wait_until(lambda: ctl.mixer.state()["has_session"])
        real_export = client.export_mix

        def _export(output_path: Path, fmt: AudioExportFormat, *, timeout_sec: float = 120.0) -> tuple[float, float]:
            _ = output_path.write_bytes(b"RIFFMIX")
            return real_export(output_path, fmt, timeout_sec=timeout_sec)

        client.export_mix = _export  # type: ignore[method-assign]
        analyzed: list[Path] = []
        ctl.lab._analyze_fn = lambda p, **kw: (analyzed.append(p), _report(p))[1]  # pyright: ignore[reportPrivateUsage]

        res = ctl.lab.send_mix_to_lab()
        assert res["path"].endswith("song__mix_for_master.wav")
        export_calls = [c for c in client.calls if c[0] == "export_mix"]
        assert export_calls and export_calls[-1][1][1] == AudioExportFormat.WAV_32_FLOAT
        _wait_until(lambda: bool(analyzed))
        assert str(analyzed[0]) == res["path"]
    finally:
        ctl.close()


def test_web_api_mastering_and_addon_envelopes(tmp_path: Path) -> None:
    ctl, _fq, _client, _events = _make_controller(tmp_path)
    try:
        api = WebApi(ctl)
        schema = api.lab_dsp_schema()
        assert schema["ok"] is True and "operations" in schema["data"]
        err = api.lab_suggest_mastering("streaming")
        assert err["ok"] is False and err["error"]["code"] == "NO_ANALYSIS"
        assert api.lab_check_delivery("MP3 320kbps", -0.5)["data"]["lossy_headroom_warning"] is True
        assert api.lab_pick_reference() == {"ok": True, "data": None}  # no window -> dialog returns nothing
        listing = api.addons_list()
        assert listing["ok"] is True
        assert {a["id"] for a in listing["data"]["addons"]} == {"matchering", "pedalboard", "audiosr"}
        bad = api.addons_install("nope")
        assert bad["ok"] is False and bad["error"]["code"] == "UNKNOWN_ADDON"
        ctl.settings.offline_mode = True
        off = api.addons_install("matchering")
        assert off["ok"] is False and off["error"]["code"] == "OFFLINE"
        assert api.lab_cancel_master()["ok"] is True
        nomix = api.mixer_send_to_lab()
        assert nomix["ok"] is False
    finally:
        ctl.close()


def test_mock_dsp_schema_is_in_sync() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("gen_mock", ROOT / "scripts" / "gen_mock_dsp_schema.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    current = (ROOT / "src" / "app" / "webui" / "static" / "js" / "mock_dsp_schema.js").read_text(encoding="utf-8")
    assert current == mod.render(), "Run: python scripts/gen_mock_dsp_schema.py"


def test_gui_process_stays_thin() -> None:
    """Mastering modules imported by the GUI must not pull numpy/scipy/soxr."""
    import subprocess
    import sys

    code = (
        "import sys; sys.path.insert(0, 'src');"
        "import app.ui_core.controller, app.webui.bridge, app.audio_lab.mastering_plan, app.audio_lab.stem_mastering, app.models.addons;"
        "bad = [m for m in ('numpy', 'scipy', 'soxr', 'soundfile', 'librosa', 'torch') if m in sys.modules];"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
