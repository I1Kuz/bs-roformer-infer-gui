from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml
from pymss_core import get_model_from_config

from app.core.paths import get_python_exe, get_src_dir, get_worker_script_path
from app.inference.adapters import AdapterError, PyMSSAdapter, ResolvedArtifacts
from app.inference.artifacts import ArtifactError, ArtifactStore
from app.inference.contracts import (
    AdapterState,
    ArtifactPolicy,
    AudioExportFormat,
    ClippingPolicy,
    ConflictPolicy,
    DevicePolicy,
    ExportPolicy,
    InferenceDevice,
    SampleRateMode,
)
from app.inference.job import JobStatus
from app.inference.job_builder import build_raw_options_for_spec
from app.inference.options import Mdx23cOptions, RoFormerOptions, ScNetOptions
from app.inference.queue_manager import QueueManager
from app.models.catalog.pymss_catalog import load_pymss_catalog, parameter_schema_for_arch
from app.models.contracts import (
    SCHEMA_VERSION,
    ArtifactSpec,
    AudioContractSpec,
    DeviceSupportSpec,
    IntegrityLevel,
    ModelPresetSpec,
    ModelSource,
    ModelSpec,
)
from app.models.local_store import LocalImportError, LocalModelStore
from app.models.manager import ModelManager, ModelMetadata
from app.storage.settings import AppSettings


class _ExplosivePickle:
    def __reduce__(self) -> tuple[Any, ...]:
        return (eval, ("1+1",))


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _tiny_arch_config(arch: str) -> dict[str, Any]:
    if arch == "mel_band_roformer":
        return {
            "audio": {"chunk_size": 256, "hop_length": 8, "n_fft": 16, "win_length": 16, "sample_rate": 44100},
            "model": {
                "dim": 16,
                "depth": 1,
                "time_transformer_depth": 1,
                "freq_transformer_depth": 1,
                "num_bands": 4,
                "dim_head": 4,
                "heads": 2,
                "stft_n_fft": 16,
                "stft_hop_length": 8,
                "stft_win_length": 16,
                "num_stems": 1,
                "stereo": True,
                "flash_attn": False,
                "sample_rate": 44100,
            },
            "training": {"instruments": ["vocals"], "target_instrument": "vocals"},
            "inference": {"chunk_size": 256, "num_overlap": 2, "dim_t": 32, "batch_size": 1},
        }
    if arch == "scnet":
        return {
            "audio": {"chunk_size": 1024, "hop_length": 128, "n_fft": 512, "win_length": 512, "sample_rate": 44100},
            "model": {
                "sources": ["drums", "bass", "other", "vocals"],
                "audio_channels": 2,
                "dims": [4, 8, 12, 16],
                "nfft": 512,
                "hop_size": 128,
                "win_size": 512,
                "normalized": True,
                "band_SR": [0.25, 0.25, 0.5],
                "band_stride": [1, 2, 4],
                "band_kernel": [3, 4, 8],
                "conv_depths": [3, 2, 1],
                "compress": 2,
                "conv_kernel": 3,
                "num_dplayer": 2,
                "expand": 1,
            },
            "training": {"instruments": ["drums", "bass", "other", "vocals"], "target_instrument": None},
            "inference": {"chunk_size": 1024, "num_overlap": 2, "dim_t": 16, "batch_size": 1},
        }
    if arch == "mdx23c":
        return {
            "audio": {
                "chunk_size": 992,
                "dim_f": 64,
                "dim_t": 32,
                "hop_length": 32,
                "n_fft": 256,
                "num_channels": 2,
                "min_mean_abs": 0.001,
                "sample_rate": 44100,
            },
            "model": {
                "scale": [2, 2],
                "bottleneck_factor": 2,
                "growth": 8,
                "num_blocks_per_scale": 1,
                "num_scales": 2,
                "num_subbands": 2,
                "num_channels": 8,
                "act": "gelu",
                "norm": "InstanceNorm",
            },
            "training": {"instruments": ["vocals", "other"], "target_instrument": None},
            "inference": {"chunk_size": 992, "num_overlap": 2, "dim_t": 32, "batch_size": 1},
        }
    raise ValueError(f"Unsupported test arch: {arch}")


def _build_tiny_pymss_assets(base_dir: Path, arch: str) -> tuple[Path, Path]:
    torch.manual_seed(77)
    base_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = _tiny_arch_config(arch)
    cfg_path = base_dir / f"tiny_{arch}.yaml"
    _ = cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")
    model, _ = get_model_from_config(arch, str(cfg_path))
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    w_path = base_dir / f"tiny_{arch}.ckpt"
    torch.save(state, w_path)
    return w_path, cfg_path


def test_phase5_full_pymss_catalog_cold_start_and_legacy_ids(tmp_path: Path) -> None:
    specs, cats = load_pymss_catalog()
    assert len(specs) == 317

    present_arches = {s.architecture for s in specs.values()}
    assert {
        "mel_band_roformer",
        "bs_roformer",
        "scnet",
        "mdx23c",
        "vr",
        "apollo",
        "bandit",
        "bandit_v2",
    } <= present_arches

    present_cats = set(cats.values())
    assert {"De-Reverb / Echo", "De-Bleed / Denoise", "Restoration", "Multi-Stem", "Vocals / Stems"} <= present_cats

    for s in specs.values():
        assert s.backend_id == "pymss_engine"
        w = next(a for a in s.artifacts if a.role == "weights")
        assert w.sha256 is not None and len(w.sha256) == 64
        assert w.size_bytes > 0

    # Cold-start subprocess check: 320 models loaded WITHOUT importing torch, pymss, pymss_core, or demucs_infer
    env = os.environ.copy()
    env["PYTHONPATH"] = str(get_src_dir())
    env["LOCALAPPDATA"] = str(tmp_path / "cold_appdata")
    code = (
        "import sys\n"
        "from app.models.manager import ModelManager\n"
        "mm = ModelManager()\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'pymss' not in sys.modules\n"
        "assert 'pymss_core' not in sys.modules\n"
        "assert 'demucs_infer' not in sys.modules\n"
        "assert len(mm.get_all_models()) >= 320\n"
        "sw = mm.get_model_spec('BS-Roformer-SW')\n"
        "assert sw is not None and len(sw.stems) == 6\n"
        "dr = mm.get_model_spec('roformer-model-bs-roformer-de-reverb')\n"
        "assert dr is not None and dr.backend_id == 'pymss_engine'\n"
        "rv = mm.get_model_spec('roformer-model-bs-roformer-vocals-revive-v3e-by-unwa')\n"
        "assert rv is not None\n"
        "rs = mm.get_model_spec('roformer-model-bs-roformer-vocals-resurrection-by-unwa')\n"
        "assert rs is not None\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


@pytest.mark.parametrize(
    ("arch", "stems"),
    [
        ("mel_band_roformer", ("vocals",)),
        ("scnet", ("drums", "bass", "other", "vocals")),
        ("mdx23c", ("vocals", "other")),
    ],
)
def test_phase5_pymss_adapter_multi_arch_tta_batch_and_callbacks(
    tmp_path: Path,
    arch: str,
    stems: tuple[str, ...],
) -> None:
    w_path, c_path = _build_tiny_pymss_assets(tmp_path / arch, arch)
    w_bytes = w_path.read_bytes()
    c_bytes = c_path.read_bytes()
    schema, _ = parameter_schema_for_arch(arch)
    spec = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id=f"pymss.test_{arch}",
        revision="1.0.0",
        name=f"Test {arch}",
        architecture=arch,
        backend_id="pymss_engine",
        source=ModelSource.BUILTIN,
        integrity_level=IntegrityLevel.SHA256,
        stems=stems,
        derived_outputs=(),
        audio_contract=AudioContractSpec(
            native_sample_rate=44100,
            canonical_channels=2,
            supported_channels=("mono", "stereo"),
            stereo_to_mono_policy="average",
            length_tolerance_samples=32,
        ),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=schema,
        presets=(ModelPresetSpec(id="balanced", label="Balanced", options={"batch_size": 2, "tta": True}),),
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename=w_path.name,
                size_bytes=len(w_bytes),
                sha256=_sha256_bytes(w_bytes),
                provider="pymss_models",
            ),
            ArtifactSpec(
                role="config",
                filename=c_path.name,
                size_bytes=len(c_bytes),
                sha256=_sha256_bytes(c_bytes),
                provider="pymss_models",
            ),
        ),
    )
    resolved = ResolvedArtifacts(
        files_by_role=MappingProxyType({"weights": (w_path,), "config": (c_path,)}),
        primary_weights=w_path,
        config_file=c_path,
    )

    opts: RoFormerOptions | ScNetOptions | Mdx23cOptions
    if arch == "mel_band_roformer":
        opts = RoFormerOptions(chunk_preset="big", roformer_overlap=2, batch_size=2, tta=True)
    elif arch == "scnet":
        opts = ScNetOptions(chunk_samples=1024, scnet_overlap=2, batch_size=2, tta=True)
    else:
        opts = Mdx23cOptions(chunk_samples=992, mdx_overlap=2, batch_size=2, tta=True)

    adapter = PyMSSAdapter()
    events: list[tuple[str, float, str]] = []
    adapter.load(spec, resolved, "cpu", 0.0, opts, lambda st, pr, tx: events.append((st, pr, tx)), precision="fp32")
    assert adapter.state == AdapterState.READY
    assert events and events[-1][0] == "loading" and events[-1][1] == 1.0

    # Normal audio with multi-chunk + TTA=True + batch_size=2
    rng = np.random.default_rng(9)
    audio = (rng.standard_normal((1300, 2)) * 0.2).astype(np.float32)
    sep_events: list[tuple[str, float, str]] = []
    out = adapter.separate(audio, 44100, opts, lambda st, pr, tx: sep_events.append((st, pr, tx)))
    assert set(out.stems.keys()) == set(stems)
    for stem_arr in out.stems.values():
        assert stem_arr.shape == (1300, 2)
        assert np.all(np.isfinite(stem_arr))
    assert any(st == "separating" for st, _pr, _tx in sep_events)

    # Edge inputs: silence, constant DC, odd length, N=1 single sample
    for edge_audio, zero_expected in (
        (np.zeros((256, 2), dtype=np.float32), True),
        (np.full((333, 2), 0.25, dtype=np.float32), False),
        (np.full((1, 2), 0.25, dtype=np.float32), False),
    ):
        edge_out = adapter.separate(edge_audio, 44100, opts, lambda _s, _p, _t: None)
        for arr in edge_out.stems.values():
            assert arr.shape == edge_audio.shape
            assert np.all(np.isfinite(arr))
            if zero_expected:
                assert float(np.max(np.abs(arr))) == 0.0

    adapter.unload()
    assert adapter.state == AdapterState.UNLOADED


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_phase5_pymss_adapter_real_cuda_tta_and_precision(tmp_path: Path) -> None:
    w_path, c_path = _build_tiny_pymss_assets(tmp_path / "mel_cuda", "mel_band_roformer")
    w_bytes, c_bytes = w_path.read_bytes(), c_path.read_bytes()
    schema, _ = parameter_schema_for_arch("mel_band_roformer")
    spec = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id="pymss.test_mel_cuda",
        revision="1.0.0",
        name="Test Mel CUDA",
        architecture="mel_band_roformer",
        backend_id="pymss_engine",
        source=ModelSource.BUILTIN,
        integrity_level=IntegrityLevel.SHA256,
        stems=("vocals",),
        derived_outputs=(),
        audio_contract=AudioContractSpec(
            native_sample_rate=44100,
            canonical_channels=2,
            supported_channels=("mono", "stereo"),
            stereo_to_mono_policy="average",
            length_tolerance_samples=32,
        ),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=schema,
        presets=(),
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename=w_path.name,
                size_bytes=len(w_bytes),
                sha256=_sha256_bytes(w_bytes),
                provider="pymss_models",
            ),
            ArtifactSpec(
                role="config",
                filename=c_path.name,
                size_bytes=len(c_bytes),
                sha256=_sha256_bytes(c_bytes),
                provider="pymss_models",
            ),
        ),
    )
    resolved = ResolvedArtifacts(
        files_by_role=MappingProxyType({"weights": (w_path,), "config": (c_path,)}),
        primary_weights=w_path,
        config_file=c_path,
    )
    opts = RoFormerOptions(chunk_preset="big", roformer_overlap=2, batch_size=2, tta=True)
    audio = np.full((600, 2), 0.15, dtype=np.float32)

    adapter_bf16 = PyMSSAdapter()
    with pytest.raises(AdapterError) as exc_bf16:
        adapter_bf16.load(spec, resolved, "cuda:0", 0.0, opts, lambda _s, _p, _t: None, precision="bf16")
    assert exc_bf16.value.code == "UNSUPPORTED_PRECISION"

    for prec in ("fp16", "fp32"):
        adapter = PyMSSAdapter()
        try:
            adapter.load(spec, resolved, "cuda:0", 0.0, opts, lambda _s, _p, _t: None, precision=prec)
            assert adapter.resolved_device == "cuda:0"
            assert adapter.resolved_precision == prec
            out = adapter.separate(audio, 44100, opts, lambda _s, _p, _t: None)
            assert out.stems["vocals"].shape == (600, 2)
            assert np.all(np.isfinite(out.stems["vocals"]))
        finally:
            adapter.unload()


def test_phase5_local_model_store_security_and_policies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    store_root = tmp_path / "managed_store"
    local_store = LocalModelStore(
        models_root=tmp_path / "models_root",
        python_exe=get_python_exe(),
    )

    _, cfg_path = _build_tiny_pymss_assets(tmp_path / "src_assets", "mel_band_roformer")

    # 1. Pickled payload rejected with UNSAFE_CHECKPOINT_PICKLE; user source file must NOT be deleted
    evil_ckpt = tmp_path / "src_assets" / "evil_pickle.ckpt"
    torch.save({"evil": _ExplosivePickle()}, evil_ckpt)
    with pytest.raises(LocalImportError) as exc_unsafe:
        _ = local_store.import_model(
            name="Evil Model",
            architecture="mel_band_roformer",
            weights_path=evil_ckpt,
            config_path=cfg_path,
            storage_policy="copy",
        )
    assert exc_unsafe.value.code == "UNSAFE_CHECKPOINT_PICKLE"
    assert evil_ckpt.is_file()  # untouched

    # 2. Disallowed architectures rejected before loading
    valid_ckpt, cfg_ckpt = _build_tiny_pymss_assets(tmp_path / "valid_assets", "mel_band_roformer")
    for bad_arch, expected_code in (
        ("apollo", "UNSAFE_CHECKPOINT_PICKLE"),
        ("htdemucs", "UNSUPPORTED_ARCHITECTURE"),
        ("demucs", "UNSUPPORTED_ARCHITECTURE"),
    ):
        with pytest.raises(LocalImportError) as exc_arch:
            _ = local_store.import_model(
                name="Blocked Arch",
                architecture=bad_arch,
                weights_path=valid_ckpt,
                config_path=cfg_ckpt,
            )
        assert exc_arch.value.code == expected_code

    # 3. Safe weights_only=True checkpoint import with "reference" policy + post-import tamper detection
    ref_spec = local_store.import_model(
        name="My Safe Checkpoint",
        architecture="mel_band_roformer",
        weights_path=valid_ckpt,
        config_path=cfg_ckpt,
        storage_policy="reference",
    )
    assert ref_spec.source == ModelSource.LOCAL
    assert ref_spec.integrity_level == IntegrityLevel.SHA256
    assert ref_spec.stems == ("vocals",)

    art_store = ArtifactStore(managed_root=store_root)
    original_bytes = valid_ckpt.read_bytes()
    resolved_ok = art_store.resolve(ref_spec, offline_mode=True)
    assert resolved_ok.primary_weights.is_file()
    assert resolved_ok.primary_weights.read_bytes() == original_bytes

    # Tamper original referenced file -> ArtifactStore detects SHA-256 mismatch
    valid_ckpt.write_bytes(b"TAMPERED_WEIGHTS")
    with pytest.raises(ArtifactError) as exc_tamper:
        _ = art_store.resolve(ref_spec, offline_mode=True)
    assert exc_tamper.value.code == "LOCAL_ARTIFACT_MODIFIED"

    # Persistence reload + removal
    reloaded = LocalModelStore(models_root=tmp_path / "models_root")
    assert ref_spec.id in reloaded.load_specs()
    assert reloaded.remove_model(ref_spec.id) is True
    assert ref_spec.id not in reloaded.load_specs()


def test_phase5_local_model_copy_e2e_worker_separation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    src_ckpt, src_cfg = _build_tiny_pymss_assets(tmp_path / "user_src", "mel_band_roformer")

    art_store = ArtifactStore(managed_root=tmp_path / "managed_models")
    local_store = LocalModelStore(models_root=tmp_path / "models_root")
    mm = ModelManager(artifact_store=art_store, local_store=local_store)

    local_spec = mm.import_local_model(
        name="My Local MelRoformer",
        architecture="mel_band_roformer",
        weights_path=src_ckpt,
        config_path=src_cfg,
        storage_policy="copy",
    )
    assert mm.get_model(local_spec.id) is not None and mm.get_model(local_spec.id).installed is True  # type: ignore[union-attr]

    # Delete original source files to prove "copy" mode independence
    src_ckpt.unlink()
    src_cfg.unlink()

    in_wav = tmp_path / "song.wav"
    mix = (np.random.default_rng(5).standard_normal((512, 2)) * 0.25).astype(np.float32)
    sf.write(in_wav, mix, 44100, subtype="FLOAT")

    out_dir = tmp_path / "e2e_out"
    events: list[str] = []
    done = threading.Event()
    finished_jobs: list[Any] = []

    def _on_update(job: Any) -> None:
        events.append(job.status.value)
        if job.status in (JobStatus.FINISHED, JobStatus.FAILED, JobStatus.CANCELLED):
            finished_jobs.append(job)
            done.set()

    qm = QueueManager(
        AppSettings(device="cpu", offline_mode=True),
        on_job_updated=_on_update,
        worker_script=get_worker_script_path(),
        python_exe=get_python_exe(),
        src_dir=get_src_dir(),
    )
    try:
        assert qm.start() is True
        raw_opts = build_raw_options_for_spec(local_spec, chunk_size_preset="Big", overlap=2, tta=True, batch_size=2)
        prep_f = qm.enqueue_async(
            input_file=in_wav,
            model_spec=local_spec,
            raw_options=raw_opts,
            device_policy=DevicePolicy(requested_device=InferenceDevice.CPU),
            artifact_policy=ArtifactPolicy(offline_mode=True),
            export_policy=ExportPolicy(
                format=AudioExportFormat.WAV_32_FLOAT,
                sample_rate_mode=SampleRateMode.MODEL_NATIVE,
                conflict_policy=ConflictPolicy.NEW_RUN_DIR,
                clipping_policy=ClippingPolicy.WARN_ONLY,
            ),
            base_output_dir=out_dir,
        )
        job = prep_f.result(timeout=10.0)
        qm.start_processing()
        import time

        deadline = time.monotonic() + 30.0
        while not done.is_set() and time.monotonic() < deadline:
            qm.process_ui_events()
            _ = done.wait(timeout=0.05)
        qm.process_ui_events()
        assert done.is_set(), f"Timed out waiting for job finish; current status={job.status}, error={job.error}"
        assert finished_jobs
        final_job = finished_jobs[-1]
        assert final_job.id == job.id
        assert final_job.status == JobStatus.FINISHED, f"error={final_job.error}"
        assert final_job.result is not None
        manifest = json.loads(Path(final_job.result.manifest_path).read_text(encoding="utf-8"))
        assert len(manifest["created_files"]) == 2
        assert (Path(final_job.result.output_dir) / f"{final_job.snapshot.output_policy.safe_track_stem}_vocals.wav").is_file()
        assert (Path(final_job.result.output_dir) / f"{final_job.snapshot.output_policy.safe_track_stem}_instrumental.wav").is_file()
    finally:
        qm.stop()


@pytest.fixture(scope="module")
def tk_root() -> Any:
    import tkinter as tk

    try:
        root = tk.Tk()
        root.withdraw()
    except tk.TclError:
        pytest.skip("No Tk display available for GUI dialog instantiation")
        return None
    yield root
    with pytest.MonkeyPatch().context():
        root.destroy()


def test_phase5_model_selector_filter_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tk_root: Any,
) -> None:
    from app.gui.dialogs.model_selector import ModelSelectorDialog

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    mm = ModelManager(artifact_store=ArtifactStore(managed_root=tmp_path / "managed_models"))

    dlg = ModelSelectorDialog(tk_root, mm, "BS-Roformer-SW")
    try:
        resolved_sw = mm.resolve_model_id("BS-Roformer-SW")
        assert resolved_sw != "BS-Roformer-SW"
        assert resolved_sw in dlg.tree.selection()

        # Filter by category
        dlg.category_var.set("De-Reverb / Echo")
        dlg._populate()  # pyright: ignore[reportPrivateUsage]
        children_dereverb = dlg.tree.get_children()
        assert children_dereverb
        for mid in children_dereverb:
            m: ModelMetadata | None = mm.get_model(mid)
            assert m is not None and m.category == "De-Reverb / Echo"

        # Search across all categories
        dlg.category_var.set("All")
        dlg.search_var.set("scnet")
        dlg._populate()  # pyright: ignore[reportPrivateUsage]
        children_scnet = dlg.tree.get_children()
        assert children_scnet
        assert any((mm.get_model(cid) is not None and mm.get_model(cid).architecture == "scnet") for cid in children_scnet)  # type: ignore[union-attr]
    finally:
        dlg.destroy()


def test_audit_vr_all_29_catalog_stems_and_space_hyphen_normalization(tmp_path: Path) -> None:
    """Every VR model in catalog maps cleanly to VR_MODEL_METADATA stems without hiding unrelated stem mismatches."""
    import pymss.modules.vocal_remover.vr_models as vrm

    from app.inference.adapters.base import resolve_stem_mapping

    specs, _ = load_pymss_catalog()
    vr_specs = [s for s in specs.values() if s.architecture == "vr"]
    assert len(vr_specs) == 29

    for spec in vr_specs:
        w_name = spec.artifacts[0].filename
        meta = vrm.VR_MODEL_METADATA[w_name]
        vr_out = (str(meta["primary_stem"]), str(meta["secondary_stem"]))
        mapped = resolve_stem_mapping(spec.stems, vr_out)
        assert set(mapped.keys()) == set(spec.stems)

    # Space/underscore/hyphen separator normalization works in both directions
    assert resolve_stem_mapping(("no_echo", "echo"), ("No Echo", "Echo")) == {"no_echo": "No Echo", "echo": "Echo"}
    assert resolve_stem_mapping(("no_drum-bass",), ("No Drum-Bass",)) == {"no_drum-bass": "No Drum-Bass"}
    # Semantically different stems still raise STEM_SET_MISMATCH
    with pytest.raises(AdapterError) as exc_bad:
        _ = resolve_stem_mapping(("reverb",), ("dry",))
    assert exc_bad.value.code == "STEM_SET_MISMATCH"

    # Config with spaces in target_instrument & multi-instrument subset maps cleanly at PyMSSAdapter.load()
    w_path, c_path = _build_tiny_pymss_assets(tmp_path / "space_stem", "mel_band_roformer")
    cfg_raw = yaml.safe_load(c_path.read_text(encoding="utf-8"))
    cfg_raw["training"]["instruments"] = ["Main Vocals", "Instrumental"]
    cfg_raw["training"]["target_instrument"] = None
    _ = c_path.write_text(yaml.safe_dump(cfg_raw, sort_keys=False), encoding="utf-8")

    schema, _ = parameter_schema_for_arch("mel_band_roformer")
    subset_spec = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id="pymss.test_space_subset",
        revision="1.0.0",
        name="Space Subset Test",
        architecture="mel_band_roformer",
        backend_id="pymss_engine",
        source=ModelSource.BUILTIN,
        integrity_level=IntegrityLevel.SHA256,
        stems=("main_vocals",),
        derived_outputs=(),
        audio_contract=AudioContractSpec(
            native_sample_rate=44100,
            canonical_channels=2,
            supported_channels=("mono", "stereo"),
            stereo_to_mono_policy="average",
            length_tolerance_samples=32,
        ),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=schema,
        presets=(),
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename=w_path.name,
                size_bytes=w_path.stat().st_size,
                sha256=_sha256_bytes(w_path.read_bytes()),
                provider="pymss_models",
            ),
            ArtifactSpec(
                role="config",
                filename=c_path.name,
                size_bytes=c_path.stat().st_size,
                sha256=_sha256_bytes(c_path.read_bytes()),
                provider="pymss_models",
            ),
        ),
    )
    resolved = ResolvedArtifacts(
        files_by_role=MappingProxyType({"weights": (w_path,), "config": (c_path,)}),
        primary_weights=w_path,
        config_file=c_path,
    )
    adapter = PyMSSAdapter()
    try:
        adapter.load(
            subset_spec,
            resolved,
            "cpu",
            0.0,
            RoFormerOptions(chunk_preset="big", roformer_overlap=2),
            lambda _s, _p, _t: None,
        )
        assert adapter._config_stem_map == {"main_vocals": "Main Vocals"}  # pyright: ignore[reportPrivateUsage]
    finally:
        adapter.unload()


def test_audit_mdx23c_and_scnet_preserve_native_chunk_size_when_none(tmp_path: Path) -> None:
    """Default PyMSS non-RoFormer options leave YAML native chunk_size intact rather than forcing 485100."""
    specs, _ = load_pymss_catalog()
    mdx_spec = next(s for s in specs.values() if s.architecture == "mdx23c")
    scnet_spec = next(s for s in specs.values() if s.architecture == "scnet")

    for spec in (mdx_spec, scnet_spec):
        raw = build_raw_options_for_spec(spec, tta=True, batch_size=2)
        assert raw["chunk_samples"] is None

    # Verify PyMSSAdapter runs MDX23C with its tiny native chunk_size=992 when chunk_samples=None
    w_path, c_path = _build_tiny_pymss_assets(tmp_path / "mdx_native", "mdx23c")
    schema, _ = parameter_schema_for_arch("mdx23c")
    tiny_mdx = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id="pymss.test_mdx_native",
        revision="1.0.0",
        name="Tiny MDX Native",
        architecture="mdx23c",
        backend_id="pymss_engine",
        source=ModelSource.BUILTIN,
        integrity_level=IntegrityLevel.SHA256,
        stems=("vocals", "other"),
        derived_outputs=(),
        audio_contract=AudioContractSpec(
            native_sample_rate=44100,
            canonical_channels=2,
            supported_channels=("mono", "stereo"),
            stereo_to_mono_policy="average",
            length_tolerance_samples=32,
        ),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=schema,
        presets=(),
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename=w_path.name,
                size_bytes=w_path.stat().st_size,
                sha256=_sha256_bytes(w_path.read_bytes()),
                provider="pymss_models",
            ),
            ArtifactSpec(
                role="config",
                filename=c_path.name,
                size_bytes=c_path.stat().st_size,
                sha256=_sha256_bytes(c_path.read_bytes()),
                provider="pymss_models",
            ),
        ),
    )
    resolved = ResolvedArtifacts(
        files_by_role=MappingProxyType({"weights": (w_path,), "config": (c_path,)}),
        primary_weights=w_path,
        config_file=c_path,
    )
    adapter = PyMSSAdapter()
    try:
        opts = Mdx23cOptions(chunk_samples=None, mdx_overlap=None, tta=False, batch_size=1)
        adapter.load(tiny_mdx, resolved, "cpu", 0.0, opts, lambda _s, _p, _t: None)
        audio = np.full((400, 2), 0.1, dtype=np.float32)
        out = adapter.separate(audio, 44100, opts, lambda _s, _p, _t: None)
        assert set(out.stems.keys()) == {"vocals", "other"}
        assert out.stems["vocals"].shape == (400, 2)
    finally:
        adapter.unload()


def test_audit_local_vr_validation_and_cache_collision_isolation(tmp_path: Path) -> None:
    """Fake VR weights are rejected; two local specs sharing weights with different configs do not collide; copy mode avoids duplicate cache."""
    local_store = LocalModelStore(models_root=tmp_path / "models_root", python_exe=get_python_exe())
    art_store = ArtifactStore(managed_root=tmp_path / "managed_store")

    # 1. Unrecognized VR weights file must be rejected (empty dict no longer accepted)
    fake_vr = tmp_path / "fake_unrecognized_vr.pth"
    torch.save({}, fake_vr)
    with pytest.raises(LocalImportError) as exc_vr:
        _ = local_store.import_model(name="Fake VR", architecture="vr", weights_path=fake_vr)
    assert exc_vr.value.code == "UNSUPPORTED_LOCAL_VR_MODEL"

    # 2. Same weights + two different configs named 'config.yaml' in reference mode -> no cache collision
    w_path, c_path_a = _build_tiny_pymss_assets(tmp_path / "src_a", "mel_band_roformer")
    cfg_a_path = tmp_path / "src_a" / "config.yaml"
    _ = cfg_a_path.write_text(c_path_a.read_text(encoding="utf-8"), encoding="utf-8")

    cfg_b_dir = tmp_path / "src_b"
    cfg_b_dir.mkdir()
    cfg_b_raw = yaml.safe_load(c_path_a.read_text(encoding="utf-8"))
    cfg_b_raw["inference"]["num_overlap"] = 4
    cfg_b_path = cfg_b_dir / "config.yaml"
    _ = cfg_b_path.write_text(yaml.safe_dump(cfg_b_raw, sort_keys=False), encoding="utf-8")

    spec_a = local_store.import_model(
        name="Same Weights A",
        architecture="mel_band_roformer",
        weights_path=w_path,
        config_path=cfg_a_path,
        storage_policy="reference",
    )
    spec_b = local_store.import_model(
        name="Same Weights B",
        architecture="mel_band_roformer",
        weights_path=w_path,
        config_path=cfg_b_path,
        storage_policy="reference",
    )
    assert spec_a.revision == spec_b.revision  # same weights sha prefix
    res_a = art_store.resolve(spec_a, offline_mode=True)
    res_b = art_store.resolve(spec_b, offline_mode=True)
    assert res_a.config_file is not None and res_b.config_file is not None
    assert res_a.config_file != res_b.config_file
    assert yaml.safe_load(res_a.config_file.read_text(encoding="utf-8"))["inference"]["num_overlap"] == 2
    assert yaml.safe_load(res_b.config_file.read_text(encoding="utf-8"))["inference"]["num_overlap"] == 4

    # 3. Copy policy resolves directly from custom_models/ without duplicating into local_verified_cache
    copy_spec = local_store.import_model(
        name="Copy Mode Model",
        architecture="mel_band_roformer",
        weights_path=w_path,
        config_path=cfg_a_path,
        storage_policy="copy",
    )
    res_copy = art_store.resolve(copy_spec, offline_mode=True)
    assert "custom_models" in res_copy.primary_weights.parts
    copy_cache_dir = tmp_path / "managed_store" / "local_verified_cache" / f"{copy_spec.id}__{copy_spec.spec_digest()[:16]}"
    assert not copy_cache_dir.exists()


def test_audit_gui_cancel_after_import_and_remove_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tk_root: Any,
) -> None:
    """Cancelling ModelSelectorDialog after local import preserves original model; local models can be removed via dialog."""
    from tkinter import messagebox

    from app.gui.dialogs.model_selector import LocalModelImportDialog, ModelSelectorDialog

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    art_store = ArtifactStore(managed_root=tmp_path / "managed_models")
    local_store = LocalModelStore(models_root=tmp_path / "models_root")
    mm = ModelManager(artifact_store=art_store, local_store=local_store)

    w_path, c_path = _build_tiny_pymss_assets(tmp_path / "gui_src", "mel_band_roformer")

    initial_model = "demucs.htdemucs"
    dlg = ModelSelectorDialog(tk_root, mm, initial_model)
    try:
        assert "Custom / Local" not in list(dlg.cat_combo["values"])

        # Pre-import through LocalModelImportDialog flow and simulate dialog returning imported_model_id
        imported_spec = mm.import_local_model(
            name="GUI Cancel Test",
            architecture="mel_band_roformer",
            weights_path=w_path,
            config_path=c_path,
            storage_policy="copy",
        )

        class _FakeImportDlg:
            imported_model_id = imported_spec.id

        monkeypatch.setattr(dlg, "wait_window", lambda _child: None)
        monkeypatch.setattr(
            LocalModelImportDialog,
            "__new__",
            classmethod(lambda cls, *_a, **_kw: _FakeImportDlg()),
        )
        dlg._on_import_local()  # pyright: ignore[reportPrivateUsage]

        assert "Custom / Local" in list(dlg.cat_combo["values"])
        assert imported_spec.id in dlg.tree.selection()
        # Cancel without clicking Select -> selected_model_id MUST stay initial_model!
        assert dlg.selected_model_id == initial_model

        # Remove local model via dialog button flow
        monkeypatch.setattr(messagebox, "askyesno", lambda *_a, **_kw: True)
        dlg._on_remove_local()  # pyright: ignore[reportPrivateUsage]
        assert mm.get_model(imported_spec.id) is None
        assert "Custom / Local" not in list(dlg.cat_combo["values"])
        assert dlg.active_model_removed is False
    finally:
        dlg.destroy()


def test_legacy_renamed_artifact_sha_discovery(tmp_path: Path) -> None:
    """ArtifactStore discovers renamed legacy checkpoints strictly via SHA-256 + size and pairs sibling YAML config."""
    weights_bytes = b"renamed-legacy-roformer-weights-payload"
    config_bytes = b"inference:\n  chunk_size: 485100\n"
    legacy_dir = tmp_path / "legacy_models" / "roformer-model-bs-roformer-sw-by-jarredou"
    legacy_dir.mkdir(parents=True)
    legacy_ckpt = legacy_dir / "BS-Rofo-SW-Fixed.ckpt"
    legacy_yaml = legacy_dir / "BS-Rofo-SW-Fixed.yaml"
    _ = legacy_ckpt.write_bytes(weights_bytes)
    _ = legacy_yaml.write_bytes(config_bytes)

    schema, presets = parameter_schema_for_arch("bs_roformer")
    spec = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id="dynamic.pymss_engine.bs_roformer.bs-roformer-sw",
        revision="dynamic-12345678",
        name="BS-Roformer-SW",
        architecture="bs_roformer",
        backend_id="pymss_engine",
        source=ModelSource.BACKEND_DYNAMIC,
        integrity_level=IntegrityLevel.SIZE_ONLY,
        stems=("vocals", "other"),
        derived_outputs=(),
        audio_contract=AudioContractSpec(
            native_sample_rate=44100,
            canonical_channels=2,
            supported_channels=("mono", "stereo"),
        ),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=schema,
        presets=presets,
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename="BS-Roformer-SW.ckpt",
                size_bytes=len(weights_bytes),
                sha256=_sha256_bytes(weights_bytes),
                provider="pymss",
            ),
            ArtifactSpec(
                role="config",
                filename="BS-Roformer-SW.yaml",
                size_bytes=0,
                sha256=None,
                provider="pymss",
            ),
        ),
        legacy_ids=("roformer-model-bs-roformer-sw-by-jarredou",),
    )

    store = ArtifactStore(managed_root=tmp_path / "managed_models", legacy_cache_dirs=(legacy_dir.parent,))
    resolved = store.resolve(spec, offline_mode=True)
    assert resolved.primary_weights == legacy_ckpt
    assert resolved.config_file == legacy_yaml

    # Extra unrelated YAML in same directory must not break sibling <weights>.yaml selection
    _ = (legacy_dir / "notes.yaml").write_text("note: backup\n", encoding="utf-8")
    resolved_multi = store.resolve(spec, offline_mode=True)
    assert resolved_multi.config_file == legacy_yaml

    # Also support <weights_filename>.yaml (e.g. foo.ckpt.yaml) alongside notes.yaml
    legacy_yaml.unlink()
    ckpt_yaml = Path(f"{legacy_ckpt}.yaml")
    _ = ckpt_yaml.write_bytes(config_bytes)
    resolved_ckpt_yaml = store.resolve(spec, offline_mode=True)
    assert resolved_ckpt_yaml.config_file == ckpt_yaml

    # Mismatching SHA-256 with same byte length must still be rejected offline
    _ = legacy_ckpt.write_bytes(b"X" * len(weights_bytes))
    with pytest.raises(ArtifactError) as exc:
        _ = store.resolve(spec, offline_mode=True)
    assert exc.value.code == "ARTIFACT_OFFLINE_MISSING"


def test_pymss_catalog_discovery_external_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_locate_pymss_catalog_json falls back to external runtime site-packages when pymss isn't in GUI env."""
    import importlib.util

    from app.models.catalog import pymss_catalog

    empty_src = tmp_path / "frozen_internal"
    empty_src.mkdir()
    runtime_dir = tmp_path / "app" / "runtime"
    runtime_dir.mkdir(parents=True)
    runtime_python = runtime_dir / "python.exe"
    _ = runtime_python.write_bytes(b"")
    ext_catalog = runtime_dir / "Lib" / "site-packages" / "pymss" / "resources" / "model_catalog.json"
    ext_catalog.parent.mkdir(parents=True)
    _ = ext_catalog.write_text('{"models": {}}', encoding="utf-8")

    monkeypatch.setattr(pymss_catalog, "get_src_dir", lambda: empty_src)
    monkeypatch.setattr(pymss_catalog, "get_python_exe", lambda: runtime_python)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None if name == "pymss" else real_find_spec(name, package),
    )

    located = pymss_catalog._locate_pymss_catalog_json()  # pyright: ignore[reportPrivateUsage]
    assert located == ext_catalog


def test_pymss_config_without_top_level_audio_section(tmp_path: Path) -> None:
    """RoFormer YAML configs omitting top-level 'audio' or containing !!python/tuple load and infer cleanly."""
    w_path, c_path = _build_tiny_pymss_assets(tmp_path / "no_audio_cfg", "mel_band_roformer")
    raw_cfg = yaml.safe_load(c_path.read_text(encoding="utf-8"))
    _ = raw_cfg.pop("audio", None)
    raw_cfg["inference"]["chunk_size"] = 512
    # Inject a !!python/tuple tag just like real PyMSS BS-RoFormer configs (e.g. gabox)
    dumped = yaml.safe_dump(raw_cfg, sort_keys=False) + "\nmeta_tuple: !!python/tuple\n- 2\n- 4\n"
    _ = c_path.write_text(dumped, encoding="utf-8")

    w_bytes = w_path.read_bytes()
    c_bytes = c_path.read_bytes()
    schema, presets = parameter_schema_for_arch("mel_band_roformer")
    spec = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id="pymss.no_audio_section",
        revision="1.0.0",
        name="No Audio Section Test",
        architecture="mel_band_roformer",
        backend_id="pymss_engine",
        source=ModelSource.BUILTIN,
        integrity_level=IntegrityLevel.SHA256,
        stems=("vocals",),
        derived_outputs=(),
        audio_contract=AudioContractSpec(
            native_sample_rate=44100,
            canonical_channels=2,
            supported_channels=("mono", "stereo"),
        ),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=schema,
        presets=presets,
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename=w_path.name,
                size_bytes=len(w_bytes),
                sha256=_sha256_bytes(w_bytes),
                provider="pymss",
            ),
            ArtifactSpec(
                role="config",
                filename=c_path.name,
                size_bytes=len(c_bytes),
                sha256=_sha256_bytes(c_bytes),
                provider="pymss",
            ),
        ),
    )
    artifacts = ResolvedArtifacts(
        files_by_role={"weights": (w_path,), "config": (c_path,)},
        primary_weights=w_path,
        config_file=c_path,
    )

    adapter = PyMSSAdapter()
    load_opts = RoFormerOptions(chunk_preset="big", roformer_overlap=2, batch_size=1, tta=False)
    try:
        adapter.load(spec, artifacts, device="cpu", vram_limit_gb=0.0, load_options=load_opts, progress_cb=lambda *_a: None)
        resolved_opts, precision = adapter.resolve_runtime_options(load_opts)
        assert precision == "fp32"
        # Big preset uses inference.chunk_size (512) aligned to model.stft_hop_length (8) -> 512
        assert resolved_opts["effective_chunk_size"] == 512

        audio = np.ones((256, 2), dtype=np.float32) * 0.1
        out = adapter.separate(audio, 44100, load_opts, lambda *_a: None)
        assert set(out.stems.keys()) == {"vocals"}
        assert out.stems["vocals"].shape == (256, 2)
    finally:
        adapter.unload()


def test_step0_mdx23c_chunk_override_updates_overlap_size(tmp_path: Path) -> None:
    """Changing chunk_samples on MDX23C with mdx_overlap=None updates overlap_size so step stays positive."""
    w_path, c_path = _build_tiny_pymss_assets(tmp_path / "mdx_ov", "mdx23c")
    raw_cfg = yaml.safe_load(c_path.read_text(encoding="utf-8"))
    raw_cfg["audio"]["chunk_size"] = 2048
    raw_cfg["inference"]["chunk_size"] = 2048
    raw_cfg["inference"]["num_overlap"] = 2
    _ = c_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    w_bytes = w_path.read_bytes()
    c_bytes = c_path.read_bytes()
    schema, presets = parameter_schema_for_arch("mdx23c")
    spec = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id="pymss.mdx23c_chunk_overlap",
        revision="1.0.0",
        name="MDX23C Overlap Fix",
        architecture="mdx23c",
        backend_id="pymss_engine",
        source=ModelSource.BUILTIN,
        integrity_level=IntegrityLevel.SHA256,
        stems=("vocals", "other"),
        derived_outputs=(),
        audio_contract=AudioContractSpec(
            native_sample_rate=44100,
            canonical_channels=2,
            supported_channels=("mono", "stereo"),
        ),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=schema,
        presets=presets,
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(role="weights", filename=w_path.name, size_bytes=len(w_bytes), sha256=_sha256_bytes(w_bytes), provider="pymss"),
            ArtifactSpec(role="config", filename=c_path.name, size_bytes=len(c_bytes), sha256=_sha256_bytes(c_bytes), provider="pymss"),
        ),
    )
    artifacts = ResolvedArtifacts(
        files_by_role={"weights": (w_path,), "config": (c_path,)},
        primary_weights=w_path,
        config_file=c_path,
    )

    adapter = PyMSSAdapter()
    load_opts = Mdx23cOptions(chunk_samples=None, mdx_overlap=None, tta=False, batch_size=1)
    try:
        adapter.load(spec, artifacts, device="cpu", vram_limit_gb=0.0, load_options=load_opts, progress_cb=lambda *_a: None)
        override_opts = Mdx23cOptions(chunk_samples=992, mdx_overlap=None, tta=False, batch_size=1)
        params = adapter._build_per_call_params(adapter._base_config, override_opts)  # pyright: ignore[reportPrivateUsage]
        assert params["chunk_size"] == 992
        # Previously stayed 1024 (>= 992); must scale to 992 - 992 // 2 = 496
        assert params["overlap_size"] == 496

        audio = np.ones((600, 2), dtype=np.float32) * 0.05
        out = adapter.separate(audio, 44100, override_opts, lambda *_a: None)
        assert set(out.stems.keys()) == {"vocals", "other"}
        assert out.stems["vocals"].shape == (600, 2)
    finally:
        adapter.unload()


def test_step0_vr_1d_aspiration_and_single_stem_subset(tmp_path: Path) -> None:
    """VR 1D Aspiration outputs normalize to (N, 2) and single-stem VR subsets avoid STEM_SET_MISMATCH."""
    from types import SimpleNamespace

    from app.inference.options import PyMssOptions

    fake_ckpt = tmp_path / "Harmonic_Noise.pth"
    _ = fake_ckpt.write_bytes(b"vr-dummy")
    schema, presets = parameter_schema_for_arch("vr")
    spec = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id="pymss.vr_aspiration",
        revision="1.0.0",
        name="VR Aspiration",
        architecture="vr",
        backend_id="pymss_engine",
        source=ModelSource.BUILTIN,
        integrity_level=IntegrityLevel.SHA256,
        stems=("no_aspiration",),
        derived_outputs=(),
        audio_contract=AudioContractSpec(native_sample_rate=44100, canonical_channels=2, supported_channels=("mono", "stereo")),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=schema,
        presets=presets,
        measured_benchmarks=(),
        artifacts=(ArtifactSpec(role="weights", filename=fake_ckpt.name, size_bytes=8, sha256=_sha256_bytes(b"vr-dummy"), provider="pymss"),),
    )

    adapter = PyMSSAdapter()
    adapter._state = AdapterState.READY  # pyright: ignore[reportPrivateUsage]
    adapter._spec = spec  # pyright: ignore[reportPrivateUsage]
    adapter._base_config = SimpleNamespace(  # pyright: ignore[reportPrivateUsage]
        audio=SimpleNamespace(sample_rate=44100),
        inference=SimpleNamespace(batch_size=2, window_size=512, aggression=5),
    )
    adapter._sep = SimpleNamespace(  # pyright: ignore[reportPrivateUsage]
        use_tta=False,
        model=SimpleNamespace(enable_tta=False, batch_size=1, use_amp=False, window_size=512, aggressiveness={"value": 0.05}),
        update_inference_params=lambda cfg, _params: cfg,
        separate=lambda _mix, pbar=False, stems=None: {
            "No Aspiration": np.ones((128,), dtype=np.float32) * 0.2,
            "Aspiration": np.zeros((128,), dtype=np.float32),
        },
        close=lambda: None,
    )

    out = adapter.separate(
        np.ones((128, 2), dtype=np.float32) * 0.2,
        44100,
        PyMssOptions(chunk_samples=None, overlap_steps=None, window_size=512, aggression=5, batch_size=1, tta=False),
        lambda *_a: None,
    )
    assert set(out.stems.keys()) == {"no_aspiration"}
    assert out.stems["no_aspiration"].shape == (128, 2)
    assert out.stems["no_aspiration"].dtype == np.float32


def test_step0_frozen_exe_never_self_spawns_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In frozen mode without runtime/python.exe, get_python_exe and WorkerClient refuse self-relaunch."""
    import app.core.paths as paths
    from app.inference import engine

    fake_app_dir = tmp_path / "frozen_app"
    fake_app_dir.mkdir()
    fake_exe = fake_app_dir / "BS-RoFormer-Infer Studio.exe"
    _ = fake_exe.write_bytes(b"MZ")
    fake_worker = tmp_path / "worker_process.py"
    _ = fake_worker.write_text("# dummy", encoding="utf-8")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    monkeypatch.setattr(paths, "get_application_dir", lambda: fake_app_dir)
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: tmp_path / "appdata")

    resolved_py = paths.get_python_exe()
    assert resolved_py != fake_exe
    assert not resolved_py.exists()

    # Even if frozen sys.executable is passed directly, WorkerClient must refuse to spawn it
    spawn_called = False

    def _fail_if_spawned(*_a: Any, **_kw: Any) -> Any:
        nonlocal spawn_called
        spawn_called = True
        raise AssertionError("Must not spawn frozen GUI exe as worker")

    monkeypatch.setattr(engine, "spawn_contained_child", _fail_if_spawned)
    client = engine.WorkerClient(lambda _ev: None, python_exe=fake_exe, worker_script=fake_worker, src_dir=tmp_path)
    assert client.start() is False
    assert spawn_called is False

    # LocalModelStore must likewise reject missing runtime / frozen GUI exe without spawning
    store_default = LocalModelStore(models_root=tmp_path / "local_models_frozen")
    assert store_default._python_exe != fake_exe  # pyright: ignore[reportPrivateUsage]
    store_explicit_exe = LocalModelStore(models_root=tmp_path / "local_models_frozen2", python_exe=fake_exe)
    w_dummy, c_dummy = _build_tiny_pymss_assets(tmp_path / "frozen_local_assets", "mel_band_roformer")

    monkeypatch.setattr(subprocess, "run", _fail_if_spawned)
    for bad_store in (store_default, store_explicit_exe):
        with pytest.raises(LocalImportError) as exc_rt:
            _ = bad_store.import_model(
                name="Should Not Spawn",
                architecture="mel_band_roformer",
                weights_path=w_dummy,
                config_path=c_dummy,
            )
        assert exc_rt.value.code == "MISSING_RUNTIME"


def test_hub_artifact_download_cancel_and_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ArtifactStore supports stdlib urllib fallback (no requests in frozen GUI), mid-stream cancel, lock protection, and safe cache deletion."""
    import builtins
    import io
    import urllib.request

    from app.inference.file_lock import ExclusiveFileLock
    from app.models.contracts import WeightsState

    payload = b"hub-model-weights-" * 4096
    schema, presets = parameter_schema_for_arch("bs_roformer")
    spec = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id="pymss.hub_dl_test",
        revision="1.0.0",
        name="Hub Download Test",
        architecture="bs_roformer",
        backend_id="pymss_engine",
        source=ModelSource.BUILTIN,
        integrity_level=IntegrityLevel.SHA256,
        stems=("vocals", "instrumental"),
        derived_outputs=(),
        audio_contract=AudioContractSpec(native_sample_rate=44100, canonical_channels=2, supported_channels=("mono", "stereo")),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=schema,
        presets=presets,
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename="hub_weights.ckpt",
                size_bytes=len(payload),
                sha256=_sha256_bytes(payload),
                provider="direct_url",
                urls=("https://example.invalid/hub_weights.ckpt",),
            ),
        ),
    )

    # Simulate frozen GUI env where `requests` is excluded
    real_import = builtins.__import__

    def _no_requests(name: str, globals: Any = None, locals: Any = None, fromlist: tuple[str, ...] = (), level: int = 0) -> Any:
        if name == "requests":
            raise ModuleNotFoundError("No module named 'requests'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _no_requests)

    cancel_evt = threading.Event()
    chunks_delivered = 0

    class _FakeResp:
        def __init__(self, trigger_cancel: bool) -> None:
            self._buf = io.BytesIO(payload)
            self._trigger_cancel = trigger_cancel
            self.headers = {"Content-Length": str(len(payload))}

        def read(self, n: int = 65536) -> bytes:
            nonlocal chunks_delivered
            chunk = self._buf.read(min(n, 8192))
            chunks_delivered += 1
            if self._trigger_cancel and chunks_delivered >= 2:
                cancel_evt.set()
            return chunk

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    store = ArtifactStore(managed_root=tmp_path / "managed_store")

    # 1. Mid-stream cancel cleans up .part/.partial and leaves MISSING
    monkeypatch.setattr(urllib.request, "urlopen", lambda _req, timeout=60: _FakeResp(trigger_cancel=True))
    with pytest.raises(ArtifactError) as exc_cancel:
        _ = store.resolve(spec, offline_mode=False, cancel_event=cancel_evt)
    assert exc_cancel.value.code == "DOWNLOAD_CANCELLED"
    assert store.inspect_weights_state(spec, verify_sha256=False) == WeightsState.MISSING
    assert store.managed_cache_bytes() == 0

    # 2. Full download via urllib succeeds, updates managed size, lock blocks delete while in use, then delete frees bytes
    cancel_evt.clear()
    progress_events: list[tuple[str, float, str]] = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda _req, timeout=60: _FakeResp(trigger_cancel=False))
    resolved = store.resolve(
        spec,
        offline_mode=False,
        progress_cb=lambda s, p, txt: progress_events.append((s, p, txt)),
        cancel_event=cancel_evt,
    )
    assert resolved.primary_weights.is_file()
    assert len(progress_events) > 0
    detail = store.inspect_storage_detail(spec, verify_sha256=True)
    assert detail.weights_state == WeightsState.PRESENT
    assert detail.location == "managed"
    assert detail.managed_bytes == len(payload)
    assert store.managed_cache_bytes() == len(payload)

    dl_lock = store._safe_model_rev_dir(spec) / ".download.lock"  # pyright: ignore[reportPrivateUsage]
    with ExclusiveFileLock(dl_lock, timeout_sec=1.0), pytest.raises(ArtifactError) as exc_busy:
        _ = store.delete_managed_artifacts(spec)
    assert exc_busy.value.code == "ARTIFACT_IN_USE"

    freed = store.delete_managed_artifacts(spec)
    assert freed == len(payload)
    assert store.managed_cache_bytes() == 0
    assert store.inspect_weights_state(spec, verify_sha256=False) == WeightsState.MISSING


def test_hub_model_manager_download_delete_and_device_compat(tmp_path: Path) -> None:
    """ModelManager exposes hub download, safe managed deletion without erasing legacy cache, and VRAM compatibility checks."""
    from app.models.contracts import BackendState, DeviceCompatibility, WeightsState

    w_bytes = b"legacy-and-managed-weight"
    legacy_dir = tmp_path / "legacy_cache" / "htdemucs"
    legacy_dir.mkdir(parents=True)

    payload_store: dict[str, bytes] = {}

    def _fake_dl(urls: Any, dest_part: Path, progress_cb: Any) -> None:
        _ = urls
        data = payload_store["bytes"]
        _ = dest_part.write_bytes(data)
        if progress_cb is not None:
            progress_cb("downloading", 1.0, "100%")

    store = ArtifactStore(managed_root=tmp_path / "managed", legacy_cache_dirs=(legacy_dir.parent,), downloader=_fake_dl)
    mm = ModelManager(artifact_store=store, local_store=LocalModelStore(models_root=tmp_path / "models_root"))
    mm.apply_runtime_probe(["demucs_infer"])

    ht_spec = mm.specs["demucs.htdemucs"]
    expected_name = ht_spec.artifacts[0].filename
    # Point test artifact to tiny deterministic payload via synthetic custom catalog test? Better: patch htdemucs spec size/sha in-memory for download check
    schema, presets = parameter_schema_for_arch("bs_roformer")
    tiny_spec = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id="pymss.hub_mgr_test",
        revision="1.0.0",
        name="Hub Mgr Test",
        architecture="bs_roformer",
        backend_id="pymss_engine",
        source=ModelSource.BUILTIN,
        integrity_level=IntegrityLevel.SHA256,
        stems=("vocals",),
        derived_outputs=(),
        audio_contract=AudioContractSpec(native_sample_rate=44100, canonical_channels=2, supported_channels=("mono", "stereo")),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True, measured_min_vram_gb=6.0),
        parameter_schema=schema,
        presets=presets,
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename=expected_name,
                size_bytes=len(w_bytes),
                sha256=_sha256_bytes(w_bytes),
                provider="direct_url",
                urls=("https://example.invalid/w.ckpt",),
            ),
        ),
        legacy_ids=("htdemucs",),
    )
    payload_store["bytes"] = w_bytes
    mm.specs[tiny_spec.id] = tiny_spec
    mm.models[tiny_spec.id] = ModelMetadata(
        id=tiny_spec.id,
        name=tiny_spec.name,
        category="Vocals / Stems",
        stems=["vocals"],
        checkpoint=expected_name,
        installed=False,
        architecture=tiny_spec.architecture,
        backend_id=tiny_spec.backend_id,
        size_bytes=len(w_bytes),
        source=tiny_spec.source.value,
    )

    info_before = mm.get_model_hub_info(tiny_spec.id, cuda_available=True, vram_gb=4.0)
    assert info_before is not None
    assert info_before.weights_state == WeightsState.MISSING
    assert info_before.backend_state == BackendState.MISSING_DEPENDENCY
    assert info_before.device_compatibility == DeviceCompatibility.INSUFFICIENT_VRAM_WARNING

    # Download into managed store first, then simulate pre-existing legacy copy as well:
    # deleting managed cache must keep legacy untouched and fall back cleanly to legacy.
    _ = mm.download_model(tiny_spec.id)
    assert mm.models[tiny_spec.id].installed is True
    assert mm.models[tiny_spec.id].storage_location == "managed"
    assert mm.get_managed_cache_bytes() == len(w_bytes)
    _ = (legacy_dir / expected_name).write_bytes(w_bytes)

    freed = mm.delete_model_cache(tiny_spec.id)
    assert freed == len(w_bytes)
    assert mm.get_managed_cache_bytes() == 0
    assert (legacy_dir / expected_name).is_file()
    assert mm.models[tiny_spec.id].installed is True
    assert mm.models[tiny_spec.id].storage_location == "legacy"

    info_after = mm.get_model_hub_info(tiny_spec.id, cuda_available=True, vram_gb=8.0)
    assert info_after is not None
    assert info_after.device_compatibility == DeviceCompatibility.COMPATIBLE


def test_hub_gui_dialog_details_filter_download_and_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tk_root: Any,
) -> None:
    """ModelSelectorDialog Hub renders details, downloads via worker thread, filters Only Installed, and deletes cache."""
    import time
    from tkinter import messagebox

    from app.gui.dialogs.model_selector import ModelSelectorDialog

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    w_bytes = b"gui-hub-weights-bytes-" * 64

    def _fake_dl(urls: Any, dest_part: Path, progress_cb: Any) -> None:
        _ = urls
        _ = dest_part.write_bytes(w_bytes)
        if progress_cb is not None:
            progress_cb("downloading", 1.0, "100% (0.1 / 0.1 MB)")

    store = ArtifactStore(managed_root=tmp_path / "managed_gui", downloader=_fake_dl)
    mm = ModelManager(artifact_store=store, local_store=LocalModelStore(models_root=tmp_path / "models_root"))
    mm.apply_runtime_probe(["pymss_engine", "demucs_infer"])

    schema, presets = parameter_schema_for_arch("bs_roformer")
    hub_spec = ModelSpec(
        schema_version=SCHEMA_VERSION,
        id="pymss.gui_hub_item",
        revision="1.0.0",
        name="GUI Hub Model",
        architecture="bs_roformer",
        backend_id="pymss_engine",
        source=ModelSource.BUILTIN,
        integrity_level=IntegrityLevel.SHA256,
        stems=("vocals",),
        derived_outputs=(),
        audio_contract=AudioContractSpec(native_sample_rate=44100, canonical_channels=2, supported_channels=("mono", "stereo")),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=schema,
        presets=presets,
        measured_benchmarks=(),
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename="gui_hub.ckpt",
                size_bytes=len(w_bytes),
                sha256=_sha256_bytes(w_bytes),
                provider="direct_url",
                urls=("https://example.invalid/gui_hub.ckpt",),
            ),
        ),
    )
    mm.specs[hub_spec.id] = hub_spec
    mm.models[hub_spec.id] = ModelMetadata(
        id=hub_spec.id,
        name=hub_spec.name,
        category="Vocals / Stems",
        stems=["vocals"],
        checkpoint="gui_hub.ckpt",
        installed=False,
        architecture=hub_spec.architecture,
        backend_id=hub_spec.backend_id,
        size_bytes=len(w_bytes),
        source=hub_spec.source.value,
    )

    changed_calls = 0

    def _on_changed() -> None:
        nonlocal changed_calls
        changed_calls += 1

    dlg = ModelSelectorDialog(
        tk_root,
        mm,
        hub_spec.id,
        cuda_available=True,
        vram_gb=8.0,
        on_models_changed=_on_changed,
    )
    try:
        assert "GUI Hub Model" in dlg.detail_title_var.get()
        assert "CUDA" in dlg.detail_device_var.get()
        assert str(dlg.btn_download["state"]) == "normal"
        assert str(dlg.btn_delete_cache["state"]) == "disabled"

        dlg._on_download()  # pyright: ignore[reportPrivateUsage]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and dlg._downloading_model_id is not None:  # pyright: ignore[reportPrivateUsage]
            tk_root.update()
            time.sleep(0.02)
        tk_root.update()

        assert mm.models[hub_spec.id].installed is True
        assert str(dlg.btn_delete_cache["state"]) == "normal"
        assert changed_calls >= 1

        # Filter to Installed only -> Hub item stays visible
        dlg.only_installed_var.set(True)
        dlg._populate()  # pyright: ignore[reportPrivateUsage]
        assert dlg.tree.exists(hub_spec.id)

        # Delete cached weights via dialog flow
        monkeypatch.setattr(messagebox, "askyesno", lambda *_a, **_kw: True)
        dlg._on_delete_cache()  # pyright: ignore[reportPrivateUsage]
        tk_root.update()
        assert mm.models[hub_spec.id].installed is False
        assert not dlg.tree.exists(hub_spec.id)  # Filtered out by Only Installed after deletion
    finally:
        dlg.destroy()


def test_pymss_non_power_of_two_nfft_precision_policy(tmp_path: Path) -> None:
    """CUDA cuFFT requires power-of-two FFT sizes in fp16; auto resolves to fp32 and explicit fp16 rejects."""
    from app.inference.adapters.base import AdapterError
    from app.inference.adapters.pymss_adapter import (
        _prepare_pymss_config_file,  # pyright: ignore[reportPrivateUsage]
        _resolve_pymss_precision,  # pyright: ignore[reportPrivateUsage]
    )

    cfg = tmp_path / "mdx_12288.yaml"
    _ = cfg.write_text("audio:\n  chunk_size: 260096\n  hop_length: 2048\n  n_fft: 12288\n  sample_rate: 44100\n", encoding="utf-8")
    _, temp_cfg, non_pow2 = _prepare_pymss_config_file(cfg, 44100)
    assert temp_cfg is None
    assert non_pow2 == 12288

    assert _resolve_pymss_precision("auto", "cuda:0", non_pow2_nfft=non_pow2) == ("fp32", False)
    assert _resolve_pymss_precision("fp32", "cuda:0", non_pow2_nfft=non_pow2) == ("fp32", False)
    with pytest.raises(AdapterError) as exc:
        _ = _resolve_pymss_precision("fp16", "cuda:0", non_pow2_nfft=non_pow2)
    assert exc.value.code == "UNSUPPORTED_PRECISION"

    assert _resolve_pymss_precision("auto", "cuda:0", non_pow2_nfft=None) == ("fp16", True)




