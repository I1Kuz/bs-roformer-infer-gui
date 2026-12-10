"""Stage P0: StemMixerEngine DSP/routing/resampling/level-match/memmap and AudioPlayerClient IPC."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.audio_engine.client import AudioPlayerClient
from app.audio_engine.contracts import (
    MixerSessionRequest,
    TrackSource,
    build_session_from_job,
    build_session_from_manifest,
)
from app.audio_engine.mixer import StemMixerEngine
from app.inference.contracts import (
    ExportedFileInfo,
    InputFingerprint,
    JobPhase,
    JobResult,
    PublishManifest,
)
from app.inference.job import Job
from app.inference.protocol import AudioExportFormat


def test_mixer_ab_level_match_solo_mute_and_resampling(tmp_path: Path) -> None:
    orig_path = tmp_path / "orig_48k.wav"
    voc_path = tmp_path / "vocals_44k.wav"
    inst_path = tmp_path / "inst_44k.wav"

    # Original at 48 kHz (amp 0.8), exported stems at 44.1 kHz (vocals=0.2, inst=0.2) with attenuation_factor=0.5
    t48 = np.full((4800, 2), 0.8, dtype=np.float32)
    sf.write(str(orig_path), t48, 48000, subtype="FLOAT")
    sf.write(str(voc_path), np.full((4410, 2), 0.2, dtype=np.float32), 44100, subtype="FLOAT")
    sf.write(str(inst_path), np.full((4410, 2), 0.3, dtype=np.float32), 44100, subtype="FLOAT")

    req = MixerSessionRequest(
        title="Test Song",
        model_name="TestModel",
        tracks=(
            TrackSource("original", "Original", "original", str(orig_path)),
            TrackSource("stem:vocals", "vocals", "stem", str(voc_path), gain=1.0),
            TrackSource("stem:inst", "inst", "stem", str(inst_path), gain=1.0),
        ),
        attenuation_factor=0.5,
        preferred_sample_rate=44100,
    )
    eng = StemMixerEngine(req)
    try:
        assert eng.sample_rate == 44100
        assert eng.total_frames == 4410
        assert len(eng.waveform_peaks) > 10

        eng.set_playing(True)
        # Mix mode: vocals (0.2) + inst (0.3) = 0.5
        blk, eof = eng.render_block(512)
        assert not eof and np.all(np.isfinite(blk))
        assert float(np.median(blk[360:])) == pytest.approx(0.5, abs=1e-3)

        # Solo vocals: crossfades from 0.5 -> 0.2; inst is silenced while keeping user's gain intact
        eng.set_track("stem:vocals", solo=True)
        blk_solo, _ = eng.render_block(1024)
        assert float(np.median(blk_solo[450:])) == pytest.approx(0.2, abs=1e-3)

        # Mute overrides solo: sound goes to 0.0
        eng.set_track("stem:vocals", mute=True)
        blk_mute, _ = eng.render_block(1024)
        assert float(np.max(np.abs(blk_mute[450:]))) < 1e-4

        # Switching to A/B Original with level_match=True: 0.8 * 0.5 = 0.4; keeps solo/mute state untouched
        eng.set_track("stem:vocals", mute=False)
        eng.set_ab_mode("original")
        blk_orig_matched, _ = eng.render_block(1024)
        assert float(np.median(blk_orig_matched[450:])) == pytest.approx(0.4, abs=1e-2)

        # Disable level match: Original plays at full 0.8
        eng.set_level_match(False)
        blk_orig_raw, _ = eng.render_block(1024)
        assert float(np.median(blk_orig_raw[450:])) == pytest.approx(0.8, abs=1e-2)

        # Switching back to Mix restores user's Solo (vocals=0.2)
        eng.set_ab_mode("mix")
        assert [t.solo for t in eng.tracks() if t.track_id == "stem:vocals"] == [True]
    finally:
        eng.close()


def test_mixer_loop_eof_memmap_and_custom_export(tmp_path: Path) -> None:
    orig_path = tmp_path / "orig.wav"
    voc_path = tmp_path / "vocals.wav"
    sf.write(str(orig_path), np.full((22050, 2), 0.7, dtype=np.float32), 44100, subtype="FLOAT")
    sf.write(str(voc_path), np.full((22050, 2), 0.25, dtype=np.float32), 44100, subtype="FLOAT")

    req = MixerSessionRequest(
        title="Loop",
        model_name="SingleStem",
        tracks=(
            TrackSource("original", "Original", "original", str(orig_path)),
            TrackSource("stem:vocals", "vocals", "stem", str(voc_path)),
            TrackSource("residual:complement", "Residual", "residual", None, mute=True),
        ),
    )
    # Tiny ram_budget forces temp memmap spill and verifies cleanup on close()
    eng = StemMixerEngine(req, ram_budget_bytes=128)
    temp_dir = eng._temp_dir  # pyright: ignore[reportPrivateUsage]
    assert temp_dir is not None and temp_dir.is_dir()
    try:
        # Unmuting residual after muting vocals produces 0.7 - 0.25 = 0.45
        eng.set_track("stem:vocals", mute=True)
        eng.set_track("residual:complement", mute=False)
        eng.set_loop(True, start_sec=0.1, end_sec=0.2)
        eng.set_playing(True)
        for _ in range(10):
            blk, eof = eng.render_block(1024)
            assert not eof and blk.shape == (1024, 2)
        assert eng.snapshot_telemetry()["position_sec"] >= 0.1  # Wrapped cleanly inside loop

        # Disabling loop reaches EOF cleanly
        eng.set_loop(False)
        _ = eng.seek(0.49)
        _, eof = eng.render_block(2048)
        assert eof

        # Export custom mix writes valid clipped/attenuated WAV
        eng.set_track("stem:vocals", mute=False, gain=1.5)
        eng.set_track("residual:complement", mute=False, gain=1.5)
        out_wav = tmp_path / "custom.wav"
        peak, atten = eng.render_custom_mix_to_file(out_wav, AudioExportFormat.WAV_24)
        assert out_wav.is_file() and peak > 1.0 and atten < 1.0
        exported, sr = sf.read(str(out_wav), dtype="float32")
        assert sr == 44100 and float(np.max(np.abs(exported))) <= 1.0
    finally:
        eng.close()
    assert not temp_dir.exists()


def test_build_session_from_job_existing_and_manifest(tmp_path: Path) -> None:
    orig = tmp_path / "song.wav"
    voc = tmp_path / "song_vocals.wav"
    inst = tmp_path / "song_inst.wav"
    for p in (orig, voc, inst):
        sf.write(str(p), np.zeros((1024, 2), dtype=np.float32), 44100)

    info_v = ExportedFileInfo("vocals", "stem", str(voc), "WAV 24-bit", 44100, 2, 1024, 0.5, 100)
    info_i = ExportedFileInfo("instrumental", "derived", str(inst), "WAV 24-bit", 44100, 2, 1024, 0.5, 100)
    res = JobResult(
        job_id="j1",
        status="Finished",
        output_dir=str(tmp_path),
        manifest_path=str(tmp_path / "manifest.json"),
        resolved_device="cuda:0",
        resolved_options={},
        source_sample_rate=44100,
        processing_sample_rate=44100,
        export_sample_rate=44100,
        attenuation_factor=0.8,
        skipped_existing=True,
        reused_from_job_id="j0",
        created_files=(),
        existing_files=(info_v, info_i),
    )
    job = Job(id="j1", input_file=str(orig), output_dir=str(tmp_path), model_id="m1", result=res)
    job.set_phase(JobPhase.FINISHED)
    session = build_session_from_job(job, model_display_name="Pretty Model")
    assert session.attenuation_factor == 0.8 and session.model_name == "Pretty Model"
    assert [t.track_id for t in session.tracks] == ["original", "stem:vocals", "derived:instrumental"]
    # Derived starts muted because vocals stem exists
    assert session.tracks[2].mute is True

    manifest = PublishManifest(
        schema_version=1,
        job_id="j1",
        committed_at="2026-12-10T00:00:00Z",
        request_digest="a" * 64,
        result_compat_digest="b" * 64,
        spec_digest="c" * 64,
        model_id="pymss.m1",
        revision="1.0.0",
        resolved_device="cuda:0",
        resolved_options={},
        input_fingerprint=InputFingerprint(10, "d" * 64),
        source_sample_rate=44100,
        processing_sample_rate=44100,
        export_sample_rate=44100,
        attenuation_factor=0.75,
        created_files=(info_v,),
    )
    mpath = tmp_path / "manifest.json"
    _ = mpath.write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
    loaded = build_session_from_manifest(mpath, original_override=orig)
    assert loaded.attenuation_factor == 0.75
    assert any(t.kind == "residual" for t in loaded.tracks)


def test_audio_player_client_ipc_roundtrip(tmp_path: Path) -> None:
    orig = tmp_path / "orig.wav"
    voc = tmp_path / "voc.wav"
    sf.write(str(orig), np.full((4410, 2), 0.4, dtype=np.float32), 44100, subtype="FLOAT")
    sf.write(str(voc), np.full((4410, 2), 0.2, dtype=np.float32), 44100, subtype="FLOAT")

    client = AudioPlayerClient(python_exe=Path(sys.executable))
    try:
        assert client.start(timeout_sec=10.0)
        info = client.load_session(
            MixerSessionRequest(
                title="IPC Song",
                model_name="M",
                tracks=(
                    TrackSource("original", "Original", "original", str(orig)),
                    TrackSource("stem:vocals", "vocals", "stem", str(voc)),
                ),
            )
        )
        assert info.sample_rate == 44100 and info.duration_sec == pytest.approx(0.1, abs=1e-3)
        assert len(info.waveform_peaks) > 10
        assert client.seek(0.05) == pytest.approx(0.05, abs=1e-3)
        client.set_ab_mode("original")
        client.set_track("stem:vocals", solo=True, gain=1.2)
        out_mix = tmp_path / "out_mix.wav"
        _ = client.export_mix(out_mix, AudioExportFormat.WAV_24)
        assert out_mix.is_file()
    finally:
        client.stop()
    assert not client.is_alive


def test_master_level_match_turns_master_down_for_listening_but_not_in_export(tmp_path: Path) -> None:
    """attenuation_factor > 1 (master louder than original): playback is level-matched, export is not."""
    orig_path = tmp_path / "orig.wav"
    master_path = tmp_path / "master.wav"
    sf.write(str(orig_path), np.full((4410, 2), 0.2, dtype=np.float32), 44100, subtype="FLOAT")
    sf.write(str(master_path), np.full((4410, 2), 0.4, dtype=np.float32), 44100, subtype="FLOAT")
    req = MixerSessionRequest(
        title="Master",
        model_name="Stem Master",
        tracks=(
            TrackSource("original", "Original", "original", str(orig_path)),
            TrackSource("master", "Master", "stem", str(master_path)),
        ),
        attenuation_factor=2.0,
    )
    eng = StemMixerEngine(req)
    try:
        eng.set_playing(True)
        for _ in range(4):  # let the gain ramp settle
            blk, _ = eng.render_block(256)
        assert float(np.median(blk)) == pytest.approx(0.2, abs=1e-3)  # master heard at the original's level
        eng.set_ab_mode("original")
        for _ in range(4):
            blk, _ = eng.render_block(256)
        assert float(np.median(blk)) == pytest.approx(0.2, abs=1e-3)  # original never boosted
        out_wav = tmp_path / "export.wav"
        _ = eng.render_custom_mix_to_file(out_wav, AudioExportFormat.WAV_32_FLOAT)
        exported, _sr = sf.read(str(out_wav), dtype="float32")
        assert float(np.median(exported)) == pytest.approx(0.4, abs=1e-4)  # real master level kept
    finally:
        eng.close()
