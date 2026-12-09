from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import socketserver
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch
from demucs_infer.htdemucs import HTDemucs

from app.core.paths import get_src_dir
from app.inference.adapters import AdapterError, DemucsAdapter, ResolvedArtifacts, create_adapter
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
    PublishManifest,
    ReadyEventPayload,
    SampleRateMode,
)
from app.inference.job import Job, JobStatus
from app.inference.job_builder import JobPreparationService, build_raw_options_for_spec
from app.inference.options import DemucsOptions, build_typed_options, validate_model_options
from app.inference.queue_manager import QueueManager
from app.models.catalog import load_builtin_catalog
from app.models.contracts import (
    SCHEMA_VERSION,
    ArtifactSpec,
    AudioContractSpec,
    BackendState,
    DeviceSupportSpec,
    IntegrityLevel,
    ModelPresetSpec,
    ModelSource,
    ModelSpec,
    ParameterFieldSpec,
    WeightsState,
)
from app.models.manager import ModelManager
from app.storage.settings import AppSettings


def _sha256_and_size(path: Path) -> tuple[int, str]:
    data = path.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def _build_tiny_htdemucs_checkpoint(
    dest_path: Path,
    stems: tuple[str, ...],
    *,
    seed_init: int = 1234,
    segment_sec: float = 7.8,
) -> tuple[Path, int, str]:
    """Creates a minimal valid HTDemucs checkpoint loadable by demucs_infer.states.load_model."""
    torch.manual_seed(seed_init)
    kwargs: dict[str, Any] = {
        "sources": list(stems),
        "audio_channels": 2,
        "channels": 8,
        "depth": 1,
        "dconv_depth": 1,
        "dconv_comp": 4,
        "t_layers": 0,
        "nfft": 4096,
        "segment": Fraction(segment_sec).limit_denominator(100),
        "use_train_segment": True,
    }
    model = HTDemucs(**kwargs)
    _ = model.eval()
    package = {
        "klass": HTDemucs,
        "args": (),
        "kwargs": kwargs,
        "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(package, dest_path)
    size_bytes, sha256_hex = _sha256_and_size(dest_path)
    return dest_path, size_bytes, sha256_hex


def _make_demucs_spec(
    *,
    model_id: str,
    architecture: str,
    stems: tuple[str, ...],
    artifacts: tuple[ArtifactSpec, ...],
    source: ModelSource = ModelSource.BUILTIN,
) -> ModelSpec:
    schema = MappingProxyType(
        {
            "segment_sec": ParameterFieldSpec(
                type="float",
                unit="seconds",
                default=7.8,
                min=2.0,
                max=7.8,
                requires_reload=False,
            ),
            "demucs_overlap": ParameterFieldSpec(
                type="float",
                unit="ratio",
                default=0.25,
                min=0.05,
                max=0.75,
                requires_reload=False,
            ),
            "shifts": ParameterFieldSpec(
                type="int",
                unit="count",
                default=0,
                min=0,
                max=10,
                requires_reload=False,
            ),
            "seed": ParameterFieldSpec(
                type="int",
                unit="seed",
                default=None,
                min=0,
                max=2147483647,
                requires_reload=False,
                nullable=True,
            ),
        }
    )
    revision = "local-abcdef012345" if source == ModelSource.LOCAL else "1.0.0"
    return ModelSpec(
        schema_version=SCHEMA_VERSION,
        id=model_id,
        revision=revision,
        name=f"Test {architecture}",
        architecture=architecture,
        backend_id="demucs_infer",
        source=source,
        integrity_level=IntegrityLevel.SHA256,
        stems=stems,
        derived_outputs=(),
        audio_contract=AudioContractSpec(
            native_sample_rate=44100,
            canonical_channels=2,
            supported_channels=("mono", "stereo"),
            stereo_to_mono_policy="average",
            length_tolerance_samples=0,
        ),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True, measured_min_vram_gb=None),
        parameter_schema=schema,
        presets=(
            ModelPresetSpec(
                id="balanced",
                label="Balanced",
                options={"segment_sec": 2.0, "demucs_overlap": 0.25, "shifts": 0},
            ),
        ),
        measured_benchmarks=(),
        artifacts=artifacts,
        legacy_ids=(),
    )


def _write_stereo_wav(path: Path, sample_rate: int = 44100, num_samples: int = 22050) -> Path:
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    left = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    right = (0.25 * np.cos(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    audio = np.stack([left, right], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sample_rate, subtype="FLOAT")
    return path


def _wait_until(predicate: Any, timeout: float = 60.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        _ = (format, args)


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def test_phase4_builtin_catalog_and_cold_start_no_ml_imports(tmp_path: Path) -> None:
    catalog = load_builtin_catalog()
    assert set(catalog.keys()) == {"demucs.htdemucs", "demucs.htdemucs_6s", "demucs.htdemucs_ft"}

    spec_4 = catalog["demucs.htdemucs"]
    assert spec_4.backend_id == "demucs_infer"
    assert spec_4.source == ModelSource.BUILTIN
    assert spec_4.stems == ("drums", "bass", "other", "vocals")
    assert spec_4.parameter_schema["segment_sec"].max == 7.8
    assert spec_4.parameter_schema["seed"].nullable is True
    assert len(spec_4.artifacts) == 1
    assert spec_4.artifacts[0].filename == "955717e8-8726e21a.th"
    assert spec_4.artifacts[0].size_bytes == 84141911

    spec_6 = catalog["demucs.htdemucs_6s"]
    assert spec_6.stems == ("drums", "bass", "other", "vocals", "guitar", "piano")
    assert spec_6.artifacts[0].filename == "5c90dfd2-34c22ccb.th"
    assert spec_6.artifacts[0].size_bytes == 54996327

    spec_ft = catalog["demucs.htdemucs_ft"]
    assert spec_ft.stems == ("drums", "bass", "other", "vocals")
    assert len(spec_ft.artifacts) == 4
    assert all(a.size_bytes == 84141271 for a in spec_ft.artifacts)

    # Cold-start subprocess check: loading catalog + ModelManager must never import torch or backends
    env = os.environ.copy()
    env["PYTHONPATH"] = str(get_src_dir())
    env["LOCALAPPDATA"] = str(tmp_path / "cold_appdata")
    code = (
        "import sys\n"
        "from app.models.manager import ModelManager\n"
        "mm = ModelManager()\n"
        "assert 'torch' not in sys.modules, 'torch imported during cold start'\n"
        "assert 'demucs_infer' not in sys.modules, 'demucs_infer imported during cold start'\n"
        "assert 'pymss' not in sys.modules, 'pymss imported during cold start'\n"
        "assert mm.get_model_spec('demucs.htdemucs_6s') is not None\n"
        "assert mm.get_model_spec('htdemucs_6s').id == 'demucs.htdemucs_6s'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"


def test_phase4_model_manager_provider_isolation_and_installed_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    store = ArtifactStore(managed_root=tmp_path / "managed_models")
    bad_pymss_cat = tmp_path / "bad_pymss_catalog.json"
    _ = bad_pymss_cat.write_text("{corrupt-json", encoding="utf-8")

    # 1) Corrupt PyMSS catalog isolates only pymss_engine and keeps builtin Demucs intact
    mm = ModelManager(artifact_store=store, pymss_catalog_path=bad_pymss_cat)
    demucs_state_cold, _ = mm.get_backend_state("demucs_infer")
    assert demucs_state_cold == BackendState.MISSING_DEPENDENCY
    assert mm.fetch_registry() is True
    state, detail = mm.get_backend_state("pymss_engine")
    assert state == BackendState.INCOMPATIBLE_RUNTIME
    assert detail is not None
    assert mm.get_backend_state("demucs_infer")[0] == BackendState.MISSING_DEPENDENCY
    assert mm.get_model("demucs.htdemucs") is not None
    assert mm.get_model("demucs.htdemucs_6s") is not None
    assert mm.get_model("demucs.htdemucs_ft") is not None
    assert mm.get_model_spec("htdemucs_6s") is not None

    # 2) PyMSS catalog returning a conflicting builtin ID cannot overwrite builtin Demucs;
    # succeeding for pymss_engine still leaves demucs_infer unavailable until runtime READY reports it.
    custom_cat = tmp_path / "pymss_test_catalog.json"
    _ = custom_cat.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "name": "htdemucs_6s.th",
                        "model_type": "htdemucs",
                        "relpath": "demucs/htdemucs_6s.th",
                        "sha256": "a" * 64,
                        "size_bytes": 1234,
                        "supported": True,
                        "primary_category": "music_stems",
                        "secondary_category": "six_stem",
                        "target_stem": "vocals",
                    },
                    {
                        "name": "bs_roformer_custom_test.ckpt",
                        "model_type": "bs_roformer",
                        "relpath": "vocals/bs_roformer_custom_test.ckpt",
                        "config_relpath": "vocals/bs_roformer_custom_test.yaml",
                        "sha256": "b" * 64,
                        "size_bytes": 4096,
                        "supported": True,
                        "primary_category": "vocal",
                        "secondary_category": "singletarget",
                        "target_stem": "vocals",
                        "aliases": ["bs-roformer-custom-test"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    mm_custom = ModelManager(artifact_store=store, pymss_catalog_path=custom_cat)
    assert mm_custom.get_backend_state("pymss_engine")[0] == BackendState.MISSING_DEPENDENCY
    assert mm_custom.get_backend_state("demucs_infer")[0] == BackendState.MISSING_DEPENDENCY

    # Runtime READY probe missing demucs_infer updates demucs_infer with concrete dependency error
    mm_custom.apply_ready_payload(
        ReadyEventPayload(
            available_backends=("pymss_engine",),
            unavailable_backends={"demucs_infer": "ModuleNotFoundError: No module named 'demucs_infer'"},
        )
    )
    assert mm_custom.get_backend_state("pymss_engine")[0] == BackendState.AVAILABLE
    demucs_missing_state, demucs_missing_detail = mm_custom.get_backend_state("demucs_infer")
    assert demucs_missing_state == BackendState.MISSING_DEPENDENCY
    assert demucs_missing_detail is not None and "demucs_infer" in demucs_missing_detail

    # Runtime READY probe confirming demucs_infer marks it AVAILABLE and preserves across fetch_registry
    mm_custom.apply_ready_payload(
        ReadyEventPayload(
            available_backends=("pymss_engine", "demucs_infer"),
            unavailable_backends={},
        )
    )
    assert mm_custom.get_backend_state("demucs_infer") == (BackendState.AVAILABLE, None)
    assert mm_custom.fetch_registry() is True
    assert mm_custom.get_backend_state("demucs_infer") == (BackendState.AVAILABLE, None)

    # Builtin entry untouched
    spec_6 = mm_custom.get_model_spec("demucs.htdemucs_6s")
    assert spec_6 is not None
    assert spec_6.source == ModelSource.BUILTIN
    assert len(spec_6.stems) == 6
    assert mm_custom.get_model("htdemucs_6s") is not None
    assert mm_custom.get_model("htdemucs_6s") == mm_custom.get_model("demucs.htdemucs_6s")

    # PyMSS dynamic entry namespaced properly and resolvable via alias
    dyn_spec = mm_custom.get_model_spec("bs-roformer-custom-test")
    assert dyn_spec is not None
    assert dyn_spec.id == "dynamic.pymss_engine.bs_roformer.bs_roformer_custom_test"
    assert mm_custom.get_model("bs-roformer-custom-test") is not None

    # 3) Builtin installed flag reflects ArtifactStore verification state
    ckpt_src, size_b, sha_h = _build_tiny_htdemucs_checkpoint(
        tmp_path / "src_ckpt" / "5c90dfd2-34c22ccb.th",
        ("drums", "bass", "other", "vocals", "guitar", "piano"),
    )
    test_catalog = tmp_path / "builtin_test.json"
    entry_dict = spec_6.to_dict()
    entry_dict["artifacts"] = [
        {
            "role": "weights",
            "filename": "5c90dfd2-34c22ccb.th",
            "size_bytes": size_b,
            "sha256": sha_h,
            "provider": "direct_url",
            "urls": ["https://example.invalid/5c90dfd2-34c22ccb.th"],
            "required": True,
        }
    ]
    _ = test_catalog.write_text(json.dumps([entry_dict]), encoding="utf-8")

    mm2 = ModelManager(catalog_path=test_catalog, artifact_store=store)
    meta_before = mm2.get_model("demucs.htdemucs_6s")
    assert meta_before is not None and meta_before.installed is False

    spec_custom = mm2.get_model_spec("demucs.htdemucs_6s")
    assert spec_custom is not None
    def _copy_ckpt(_urls: Any, dest: Path, _cb: Any) -> None:
        _ = dest.write_bytes(ckpt_src.read_bytes())

    store_offline_store = ArtifactStore(
        managed_root=tmp_path / "managed_models",
        downloader=_copy_ckpt,
    )
    _ = store_offline_store.resolve(spec_custom, offline_mode=False)
    mm2.refresh_installed_status()
    meta_after = mm2.get_model("demucs.htdemucs_6s")
    assert meta_after is not None and meta_after.installed is True


def test_phase4_demucs_adapter_cpu_cuda_ft_diagonal_seed_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for Phase 4 Demucs precision/GPU test"

    adapter = create_adapter("demucs_infer")
    assert isinstance(adapter, DemucsAdapter)

    # 1) Security check: ModelSource.LOCAL rejected
    ckpt_4, s4, h4 = _build_tiny_htdemucs_checkpoint(
        tmp_path / "local.th", ("drums", "bass", "other", "vocals"), seed_init=10
    )
    local_spec = _make_demucs_spec(
        model_id="local.untrusted-demucs",
        architecture="htdemucs",
        stems=("drums", "bass", "other", "vocals"),
        artifacts=(ArtifactSpec(role="weights", filename="local.th", size_bytes=s4, sha256=h4, provider="local"),),
        source=ModelSource.LOCAL,
    )
    local_artifacts = ResolvedArtifacts(
        files_by_role=MappingProxyType({"weights": (ckpt_4,)}),
        primary_weights=ckpt_4,
    )
    with pytest.raises(AdapterError) as exc_local:
        adapter.load(local_spec, local_artifacts, "cpu", 0.0, DemucsOptions(segment_sec=2.0, demucs_overlap=0.25, shifts=0, seed=None), lambda *_: None)
    assert exc_local.value.code == "UNSAFE_CHECKPOINT_PICKLE"
    assert exc_local.value.recoverable is False

    # 2) 6-stem CPU + silence + DC + odd length + segment > max_allowed_segment rejection
    ckpt_6, s6, h6 = _build_tiny_htdemucs_checkpoint(
        tmp_path / "ht6.th", ("drums", "bass", "other", "vocals", "guitar", "piano"), seed_init=21
    )
    spec_6 = _make_demucs_spec(
        model_id="demucs.htdemucs_6s",
        architecture="htdemucs_6s",
        stems=("drums", "bass", "other", "vocals", "guitar", "piano"),
        artifacts=(ArtifactSpec(role="weights", filename="ht6.th", size_bytes=s6, sha256=h6, provider="direct_url"),),
    )
    art_6 = ResolvedArtifacts(
        files_by_role=MappingProxyType({"weights": (ckpt_6,)}),
        primary_weights=ckpt_6,
    )
    opts_seg2 = DemucsOptions(segment_sec=2.0, demucs_overlap=0.25, shifts=0, seed=11)
    adapter.validate(spec_6, opts_seg2, art_6)
    adapter.load(spec_6, art_6, "cpu", 0.0, opts_seg2, lambda *_: None, precision="auto")
    assert adapter.resolved_device == "cpu"
    assert adapter.resolved_precision == "fp32"
    assert adapter.max_allowed_segment == pytest.approx(7.8)

    with pytest.raises(Exception) as exc_seg:
        _ = adapter.resolve_runtime_options(DemucsOptions(segment_sec=8.0, demucs_overlap=0.25, shifts=0, seed=None))
    assert "segment_sec" in str(exc_seg.value)

    odd_n = 22053
    rng = np.random.default_rng(7)
    audio_odd = (0.1 * rng.standard_normal((odd_n, 2))).astype(np.float32)
    out_6_cpu = adapter.separate(audio_odd, 44100, opts_seg2, lambda *_: None)
    assert set(out_6_cpu.stems.keys()) == {"drums", "bass", "other", "vocals", "guitar", "piano"}
    for stem_arr in out_6_cpu.stems.values():
        assert stem_arr.shape == (odd_n, 2)
        assert stem_arr.dtype == np.float32
        assert np.all(np.isfinite(stem_arr))

    silence = np.zeros((11025, 2), dtype=np.float32)
    out_silence = adapter.separate(silence, 44100, opts_seg2, lambda *_: None)
    assert all(float(np.max(np.abs(v))) == 0.0 for v in out_silence.stems.values())

    dc = np.full((11025, 2), 0.25, dtype=np.float32)
    out_dc = adapter.separate(dc, 44100, opts_seg2, lambda *_: None)
    assert all(np.all(np.isfinite(v)) for v in out_dc.stems.values())

    # Single-sample non-zero inputs (N == 1) must not produce NaN from Bessel-corrected std()
    one_sample_const = np.full((1, 2), 0.25, dtype=np.float32)
    out_one_const = adapter.separate(one_sample_const, 44100, opts_seg2, lambda *_: None)
    for stem_arr in out_one_const.stems.values():
        assert stem_arr.shape == (1, 2)
        assert np.all(np.isfinite(stem_arr))

    one_sample_asym = np.array([[0.25, -0.15]], dtype=np.float32)
    out_one_asym = adapter.separate(one_sample_asym, 44100, opts_seg2, lambda *_: None)
    for stem_arr in out_one_asym.stems.values():
        assert stem_arr.shape == (1, 2)
        assert np.all(np.isfinite(stem_arr))
    adapter.unload()

    # 3) Real CUDA GPU execution across fp32, fp16, bf16 + seed determinism with shifts=2
    opts_seeded = DemucsOptions(segment_sec=2.0, demucs_overlap=0.25, shifts=2, seed=4242)
    for prec in ("fp32", "fp16", "bf16"):
        adapter.load(spec_6, art_6, "cuda", 0.0, opts_seeded, lambda *_: None, precision=prec)
        assert adapter.resolved_device == "cuda:0"
        assert adapter.resolved_precision == prec
        res_a = adapter.separate(audio_odd, 44100, opts_seeded, lambda *_: None)
        res_b = adapter.separate(audio_odd, 44100, opts_seeded, lambda *_: None)
        for sname in spec_6.stems:
            assert res_a.stems[sname].shape == (odd_n, 2)
            assert np.all(np.isfinite(res_a.stems[sname]))
            assert np.array_equal(res_a.stems[sname], res_b.stems[sname]), f"seed determinism failed for {prec}/{sname}"
        adapter.unload()

    # 4) htdemucs_ft 4-component BagOfModels diagonal weights proof
    ft_stems = ("drums", "bass", "other", "vocals")
    ft_ckpts: list[tuple[Path, int, str]] = []
    for idx in range(4):
        ft_ckpts.append(
            _build_tiny_htdemucs_checkpoint(tmp_path / f"ft_{idx}.th", ft_stems, seed_init=100 + idx)
        )
    ft_artifacts_spec = tuple(
        ArtifactSpec(role="weights", filename=p.name, size_bytes=sz, sha256=sh, provider="direct_url")
        for p, sz, sh in ft_ckpts
    )
    ft_spec = _make_demucs_spec(
        model_id="demucs.htdemucs_ft",
        architecture="htdemucs_ft",
        stems=ft_stems,
        artifacts=ft_artifacts_spec,
    )
    art_ft_a = ResolvedArtifacts(
        files_by_role=MappingProxyType({"weights": tuple(p for p, _, _ in ft_ckpts)}),
        primary_weights=ft_ckpts[0][0],
    )
    adapter.load(ft_spec, art_ft_a, "cuda", 0.0, opts_seg2, lambda *_: None, precision="fp32")
    assert adapter._bag.weights == [  # pyright: ignore[reportPrivateUsage]
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    ft_out_a = adapter.separate(audio_odd, 44100, opts_seg2, lambda *_: None)
    adapter.unload()

    # Replace ONLY specialist #1 (bass) with a differently-initialized checkpoint; drums/other/vocals MUST stay identical!
    ckpt_bass_alt, sz_b, sh_b = _build_tiny_htdemucs_checkpoint(tmp_path / "ft_1_alt.th", ft_stems, seed_init=999)
    ft_ckpts_alt = [ft_ckpts[0], (ckpt_bass_alt, sz_b, sh_b), ft_ckpts[2], ft_ckpts[3]]
    art_ft_b = ResolvedArtifacts(
        files_by_role=MappingProxyType({"weights": tuple(p for p, _, _ in ft_ckpts_alt)}),
        primary_weights=ft_ckpts_alt[0][0],
    )
    adapter.load(ft_spec, art_ft_b, "cuda", 0.0, opts_seg2, lambda *_: None, precision="fp32")
    ft_out_b = adapter.separate(audio_odd, 44100, opts_seg2, lambda *_: None)
    assert np.array_equal(ft_out_a.stems["drums"], ft_out_b.stems["drums"])
    assert np.array_equal(ft_out_a.stems["other"], ft_out_b.stems["other"])
    assert np.array_equal(ft_out_a.stems["vocals"], ft_out_b.stems["vocals"])
    assert not np.array_equal(ft_out_a.stems["bass"], ft_out_b.stems["bass"])

    # 5) CUDA OOM puts adapter into POISONED until unload()
    import demucs_infer.apply as apply_mod

    monkeypatch.setattr(
        apply_mod,
        "apply_model",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")),
    )
    with pytest.raises(AdapterError) as exc_oom:
        _ = adapter.separate(audio_odd, 44100, opts_seg2, lambda *_: None)
    assert exc_oom.value.code == "CUDA_OOM"
    assert exc_oom.value.recoverable is False
    assert adapter.state == AdapterState.POISONED
    with pytest.raises(AdapterError) as exc_poison:
        _ = adapter.separate(audio_odd, 44100, opts_seg2, lambda *_: None)
    assert exc_poison.value.code == "ADAPTER_POISONED"
    adapter.unload()
    assert adapter.state == AdapterState.UNLOADED


def test_phase4_artifact_store_http_partial_and_corruption_recovery(tmp_path: Path) -> None:
    srv_dir = tmp_path / "http_srv"
    ckpt_path, size_b, sha_h = _build_tiny_htdemucs_checkpoint(
        srv_dir / "5c90dfd2-34c22ccb.th",
        ("drums", "bass", "other", "vocals", "guitar", "piano"),
    )

    handler = functools.partial(_QuietHandler, directory=str(srv_dir))
    server = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        spec = _make_demucs_spec(
            model_id="demucs.htdemucs_6s",
            architecture="htdemucs_6s",
            stems=("drums", "bass", "other", "vocals", "guitar", "piano"),
            artifacts=(
                ArtifactSpec(
                    role="weights",
                    filename="5c90dfd2-34c22ccb.th",
                    size_bytes=size_b,
                    sha256=sha_h,
                    provider="direct_url",
                    urls=(f"http://127.0.0.1:{port}/{ckpt_path.name}",),
                ),
            ),
        )
        store = ArtifactStore(managed_root=tmp_path / "managed")

        # Offline missing fails loudly
        with pytest.raises(ArtifactError) as exc_off:
            _ = store.resolve(spec, offline_mode=True)
        assert exc_off.value.code == "ARTIFACT_OFFLINE_MISSING"

        # Leave stale .partial + corrupted file in managed directory -> PARTIAL first, then online resolve heals cleanly
        mdir = store._safe_model_rev_dir(spec)  # pyright: ignore[reportPrivateUsage]
        (mdir / ".partial").mkdir(parents=True, exist_ok=True)
        _ = (mdir / ".partial" / f"{ckpt_path.name}.part").write_bytes(b"stale partial")
        _ = (mdir / ckpt_path.name).write_bytes(b"corrupt data" * 100)
        assert store.inspect_weights_state(spec) == WeightsState.PARTIAL

        resolved = store.resolve(spec, offline_mode=False)
        assert resolved.primary_weights.is_file()
        assert store.inspect_weights_state(spec) == WeightsState.PRESENT
        assert (mdir / ".ready.json").is_file()

        # Offline resolve works cleanly once verified
        resolved_off = store.resolve(spec, offline_mode=True)
        assert resolved_off.primary_weights == resolved.primary_weights

        # Corrupt weight file again -> inspect reports CORRUPTED and re-download repairs
        _ = resolved.primary_weights.write_bytes(b"tampered bytes")
        assert store.inspect_weights_state(spec) == WeightsState.CORRUPTED
        resolved_repaired = store.resolve(spec, offline_mode=False)
        assert _sha256_and_size(resolved_repaired.primary_weights) == (size_b, sha_h)
        assert store.inspect_weights_state(spec) == WeightsState.PRESENT
    finally:
        server.shutdown()
        server.server_close()


def test_phase4_end_to_end_queue_worker_demucs_vertical_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))

    srv_dir = tmp_path / "http_srv"
    ckpt_path, size_b, sha_h = _build_tiny_htdemucs_checkpoint(
        srv_dir / "5c90dfd2-34c22ccb.th",
        ("drums", "bass", "other", "vocals", "guitar", "piano"),
    )
    handler = functools.partial(_QuietHandler, directory=str(srv_dir))
    server = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    # Build a test catalog.json identical in schema to production builtin.json, pointing URL to local HTTP
    prod_catalog = load_builtin_catalog()
    ht6_dict = prod_catalog["demucs.htdemucs_6s"].to_dict()
    ht6_dict["presets"] = [
        {"id": "balanced", "label": "Balanced", "options": {"segment_sec": 2.0, "demucs_overlap": 0.25, "shifts": 0}}
    ]
    ht6_dict["artifacts"] = [
        {
            "role": "weights",
            "filename": ckpt_path.name,
            "size_bytes": size_b,
            "sha256": sha_h,
            "provider": "direct_url",
            "urls": [f"http://127.0.0.1:{port}/{ckpt_path.name}"],
            "required": True,
        }
    ]
    custom_catalog = tmp_path / "builtin_e2e.json"
    _ = custom_catalog.write_text(json.dumps([ht6_dict]), encoding="utf-8")

    settings = AppSettings(selected_model="demucs.htdemucs_6s", device=InferenceDevice.CUDA.value, offline_mode=False)
    qm = QueueManager(settings, lambda _job: None, python_exe=Path(sys.executable))
    server_running = True
    try:
        assert qm.start() is True
        mm = ModelManager(catalog_path=custom_catalog)
        spec_6 = mm.get_model_spec("demucs.htdemucs_6s")
        assert spec_6 is not None

        # Verify GUI option resolver selects Demucs parameters, never RoFormer keys
        raw_opts = build_raw_options_for_spec(
            spec_6, chunk_size_preset=settings.chunk_size_preset, overlap=settings.overlap
        )
        assert set(raw_opts.keys()) == {"segment_sec", "demucs_overlap", "shifts"}
        _ = validate_model_options(spec_6, raw_opts)
        validated = build_typed_options(spec_6, raw_opts)
        assert isinstance(validated, DemucsOptions)

        # 48 kHz input audio tests soxr resampling into 44.1 kHz native rate and back to 48 kHz source rate
        wav_in = _write_stereo_wav(tmp_path / "input" / "song_48k.wav", sample_rate=48000, num_samples=24017)
        out_root = tmp_path / "output"
        export_compat = ExportPolicy(
            format=AudioExportFormat.WAV_16,
            sample_rate_mode=SampleRateMode.SOURCE,
            conflict_policy=ConflictPolicy.SKIP_IF_COMPATIBLE,
            clipping_policy=ClippingPolicy.WARN_ONLY,
        )

        # 1) First run: downloads checkpoint via HTTP -> separates 6 stems -> writes manifest.json
        compat_opts: dict[str, object] = {**raw_opts, "seed": 42}
        job1 = qm.enqueue_async(
            input_file=str(wav_in),
            model_spec=spec_6,
            raw_options=compat_opts,
            device_policy=DevicePolicy(requested_device=InferenceDevice.CUDA, vram_limit_gb=0.0),
            artifact_policy=ArtifactPolicy(offline_mode=False),
            export_policy=export_compat,
            base_output_dir=str(out_root),
        ).result(timeout=15.0)

        qm.start_processing()
        assert _wait_until(lambda: job1.is_terminal, timeout=60.0), f"job1 stuck: {job1.status} {job1.error}"
        assert job1.status == JobStatus.FINISHED, job1.error
        assert job1.result is not None
        assert job1.result.skipped_existing is False
        assert len(job1.result.created_files) == 6
        assert job1.result.source_sample_rate == 48000
        assert job1.result.processing_sample_rate == 44100
        assert job1.result.export_sample_rate == 48000

        out_dir_1 = Path(job1.result.output_dir)
        assert (out_dir_1 / "manifest.json").is_file()
        assert {f.stem for f in job1.result.created_files} == set(spec_6.stems)
        for stem in spec_6.stems:
            stem_file = out_dir_1 / f"song_48k_{stem}.wav"
            assert stem_file.is_file(), f"Missing stem file {stem_file}"
            data, sr = sf.read(str(stem_file), dtype="float32")
            assert sr == 48000
            assert data.shape == (24017, 2)

        mm.refresh_installed_status()
        meta = mm.get_model("demucs.htdemucs_6s")
        assert meta is not None and meta.installed is True

        # Shut down HTTP server before run 2 -> proves offline_mode reuses verified cache and skips compatible!
        server_running = False
        server.shutdown()
        server.server_close()

        job2 = qm.enqueue_async(
            input_file=str(wav_in),
            model_spec=spec_6,
            raw_options=compat_opts,
            device_policy=DevicePolicy(requested_device=InferenceDevice.CUDA, vram_limit_gb=0.0),
            artifact_policy=ArtifactPolicy(offline_mode=True),
            export_policy=export_compat,
            base_output_dir=str(out_root),
        ).result(timeout=15.0)
        qm.start_processing()
        assert _wait_until(lambda: job2.is_terminal, timeout=60.0), f"job2 stuck: {job2.status} {job2.error}"
        assert job2.status == JobStatus.FINISHED, job2.error
        assert job2.result is not None
        assert job2.result.skipped_existing is True
        assert job2.result.reused_from_job_id == job1.id
        assert len(job2.result.created_files) == 0
        assert len(job2.result.existing_files) == 6

        # 2b) Unspecified seed=None with shifts=2 MUST resolve to concrete int before digest & manifest,
        # and re-running with saved resolved_options reproduces bit-exact stem audio and result_compat_digest.
        job_unseeded = qm.enqueue_async(
            input_file=str(wav_in),
            model_spec=spec_6,
            raw_options={"segment_sec": 2.0, "demucs_overlap": 0.25, "shifts": 2, "seed": None},
            device_policy=DevicePolicy(requested_device=InferenceDevice.CUDA, vram_limit_gb=0.0),
            artifact_policy=ArtifactPolicy(offline_mode=True),
            export_policy=ExportPolicy(
                format=AudioExportFormat.WAV_32_FLOAT,
                sample_rate_mode=SampleRateMode.MODEL_NATIVE,
                conflict_policy=ConflictPolicy.NEW_RUN_DIR,
                clipping_policy=ClippingPolicy.WARN_ONLY,
            ),
            base_output_dir=str(out_root),
        ).result(timeout=15.0)
        qm.start_processing()
        assert _wait_until(lambda: job_unseeded.is_terminal, timeout=60.0), (
            f"job_unseeded stuck: {job_unseeded.status} {job_unseeded.error}"
        )
        assert job_unseeded.status == JobStatus.FINISHED, job_unseeded.error
        assert job_unseeded.result is not None
        resolved_seed = job_unseeded.result.resolved_options.get("seed")
        assert isinstance(resolved_seed, int) and not isinstance(resolved_seed, bool) and resolved_seed >= 0
        manifest_a = PublishManifest.from_dict(json.loads(Path(job_unseeded.result.manifest_path).read_text(encoding="utf-8")))
        assert manifest_a.resolved_options.get("seed") == resolved_seed

        replay_raw_opts: dict[str, object] = {
            k: v
            for k, v in job_unseeded.result.resolved_options.items()
            if k in spec_6.parameter_schema
        }
        job_replay = qm.enqueue_async(
            input_file=str(wav_in),
            model_spec=spec_6,
            raw_options=replay_raw_opts,
            device_policy=DevicePolicy(requested_device=InferenceDevice.CUDA, vram_limit_gb=0.0),
            artifact_policy=ArtifactPolicy(offline_mode=True),
            export_policy=ExportPolicy(
                format=AudioExportFormat.WAV_32_FLOAT,
                sample_rate_mode=SampleRateMode.MODEL_NATIVE,
                conflict_policy=ConflictPolicy.NEW_RUN_DIR,
                clipping_policy=ClippingPolicy.WARN_ONLY,
            ),
            base_output_dir=str(out_root),
        ).result(timeout=15.0)
        qm.start_processing()
        assert _wait_until(lambda: job_replay.is_terminal, timeout=60.0), (
            f"job_replay stuck: {job_replay.status} {job_replay.error}"
        )
        assert job_replay.status == JobStatus.FINISHED, job_replay.error
        assert job_replay.result is not None
        manifest_b = PublishManifest.from_dict(json.loads(Path(job_replay.result.manifest_path).read_text(encoding="utf-8")))
        assert manifest_b.result_compat_digest == manifest_a.result_compat_digest
        dir_a = Path(job_unseeded.result.output_dir)
        dir_b = Path(job_replay.result.output_dir)
        for stem in spec_6.stems:
            arr_a, _ = sf.read(str(dir_a / f"song_48k_{stem}.wav"), dtype="float32")
            arr_b, _ = sf.read(str(dir_b / f"song_48k_{stem}.wav"), dtype="float32")
            assert np.array_equal(arr_a, arr_b), f"Replayed stem {stem} differed despite matching resolved seed"

        # 3) Mid-run cancellation -> subsequent job recovers cleanly
        long_wav = _write_stereo_wav(tmp_path / "input" / "long_cancel.wav", sample_rate=44100, num_samples=44100 * 6)
        job3 = qm.enqueue_async(
            input_file=str(long_wav),
            model_spec=spec_6,
            raw_options={"segment_sec": 2.0, "demucs_overlap": 0.5, "shifts": 10, "seed": 1},
            device_policy=DevicePolicy(requested_device=InferenceDevice.CPU, vram_limit_gb=0.0),
            artifact_policy=ArtifactPolicy(offline_mode=True),
            export_policy=ExportPolicy(
                format=AudioExportFormat.WAV_32_FLOAT,
                sample_rate_mode=SampleRateMode.MODEL_NATIVE,
                conflict_policy=ConflictPolicy.NEW_RUN_DIR,
                clipping_policy=ClippingPolicy.WARN_ONLY,
            ),
            base_output_dir=str(out_root),
        ).result(timeout=15.0)
        qm.start_processing()
        assert _wait_until(lambda: job3.status == JobStatus.PROCESSING, timeout=30.0)
        qm.cancel_all()
        assert _wait_until(lambda: job3.is_terminal, timeout=30.0)
        assert job3.status == JobStatus.CANCELLED

        # Follow-up job runs cleanly after worker generation restart/cancel
        job4 = qm.enqueue_async(
            input_file=str(wav_in),
            model_spec=spec_6,
            raw_options=raw_opts,
            device_policy=DevicePolicy(requested_device=InferenceDevice.CUDA, vram_limit_gb=0.0),
            artifact_policy=ArtifactPolicy(offline_mode=True),
            export_policy=ExportPolicy(
                format=AudioExportFormat.WAV_32_FLOAT,
                sample_rate_mode=SampleRateMode.MODEL_NATIVE,
                conflict_policy=ConflictPolicy.NEW_RUN_DIR,
                clipping_policy=ClippingPolicy.WARN_ONLY,
            ),
            base_output_dir=str(out_root),
        ).result(timeout=15.0)
        qm.start_processing()
        assert _wait_until(lambda: job4.is_terminal, timeout=60.0), f"job4 stuck: {job4.status} {job4.error}"
        assert job4.status == JobStatus.FINISHED, job4.error
        assert job4.result is not None
        assert Path(job4.result.output_dir) != out_dir_1
        assert len(job4.result.created_files) == 6
    finally:
        qm.stop()
        if server_running:
            server.shutdown()
            server.server_close()


def test_phase4_snapshot_prep_matches_gui_selection_rules(tmp_path: Path) -> None:
    catalog = load_builtin_catalog()
    spec_ft = catalog["demucs.htdemucs_ft"]
    wav_in = _write_stereo_wav(tmp_path / "track.wav", sample_rate=44100, num_samples=8820)
    raw_opts = build_raw_options_for_spec(spec_ft, chunk_size_preset="Big", overlap=6)
    assert raw_opts == {"segment_sec": 7.8, "demucs_overlap": 0.25, "shifts": 1}

    prep = JobPreparationService()
    snap = prep.prepare_snapshot(
        input_file=str(wav_in),
        model_spec=spec_ft,
        raw_options=raw_opts,
        device_policy=DevicePolicy(requested_device=InferenceDevice.AUTO, vram_limit_gb=0.0),
        artifact_policy=ArtifactPolicy(offline_mode=True),
        export_policy=ExportPolicy(
            format=AudioExportFormat.FLAC,
            sample_rate_mode=SampleRateMode.MODEL_NATIVE,
            conflict_policy=ConflictPolicy.NEW_RUN_DIR,
            clipping_policy=ClippingPolicy.WARN_ONLY,
        ),
        base_output_dir=str(tmp_path / "out"),
    )
    assert snap.model_spec_snapshot.id == "demucs.htdemucs_ft"
    assert snap.artifact_policy.offline_mode is True
    assert snap.model_options["segment_sec"] == 7.8
    assert snap.model_options["demucs_overlap"] == 0.25
    assert snap.model_options["shifts"] == 1
    assert snap.model_options["seed"] is None


def test_phase4_gui_progress_updates_never_hash_weights_on_tk_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.gui.main_window import MainWindow
    from app.inference import artifacts as artifacts_mod

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    store = ArtifactStore(managed_root=tmp_path / "managed_models")
    catalog = load_builtin_catalog()
    spec_6 = catalog["demucs.htdemucs_6s"]
    ckpt_src, size_b, sha_h = _build_tiny_htdemucs_checkpoint(
        tmp_path / "src_ckpt" / "5c90dfd2-34c22ccb.th",
        ("drums", "bass", "other", "vocals", "guitar", "piano"),
    )
    spec_dict = spec_6.to_dict()
    spec_dict["artifacts"] = [
        {
            "role": "weights",
            "filename": ckpt_src.name,
            "size_bytes": size_b,
            "sha256": sha_h,
            "provider": "direct_url",
            "urls": ["https://example.invalid/5c90dfd2-34c22ccb.th"],
            "required": True,
        }
    ]
    cat_file = tmp_path / "cat.json"
    _ = cat_file.write_text(json.dumps([spec_dict]), encoding="utf-8")

    # Monitor full SHA-256 hashing and weight inspection calls
    digest_threads: list[int] = []
    orig_compute = artifacts_mod.compute_file_digest

    def _spy_digest(path: Path) -> tuple[int, str]:
        digest_threads.append(threading.get_ident())
        return orig_compute(path)

    monkeypatch.setattr(artifacts_mod, "compute_file_digest", _spy_digest)

    # Pre-populate verified checkpoint in ArtifactStore so SHA-256 hashing WOULD happen if called
    def _copy(_u: Any, dest: Path, _cb: Any) -> None:
        _ = dest.write_bytes(ckpt_src.read_bytes())

    writer_store = ArtifactStore(managed_root=tmp_path / "managed_models", downloader=_copy)
    spec_custom = ModelSpec.from_dict(spec_dict)
    _ = writer_store.resolve(spec_custom, offline_mode=False)
    digest_threads.clear()

    # Cold ModelManager init must NOT compute SHA-256 digests on the main thread
    mm = ModelManager(catalog_path=cat_file, artifact_store=store)
    assert digest_threads == []
    meta_cold = mm.get_model("demucs.htdemucs_6s")
    assert meta_cold is not None and meta_cold.installed is True

    # Construct lightweight MainWindow-like harness reusing the real MainWindow progress handlers
    scheduled_callbacks: list[Any] = []
    done_event = threading.Event()
    main_tid = threading.get_ident()

    class _FakeQueuePanel:
        def update_job(self, _job: Job) -> None:
            pass

    class _FakeQM:
        is_running = True

    class _FakeStatusVar:
        def set(self, _val: str) -> None:
            pass

    class _FakeWin:
        def __init__(self) -> None:
            self.model_manager = mm
            self.queue_panel = _FakeQueuePanel()
            self.queue_manager = _FakeQM()
            self.status_var = _FakeStatusVar()
            self._status_refresh_lock = threading.Lock()
            self._status_refresh_inflight = False
            self._status_refresh_rerun = False
            self._closing = False

        def _update_start_button(self) -> None:
            pass

        def _update_model_card(self) -> None:
            done_event.set()

        def _safe_after(self, _ms: int, func: Any, *args: Any) -> None:
            scheduled_callbacks.append((func, args))
            func(*args)

        def _schedule_installed_status_refresh(self) -> None:
            MainWindow._schedule_installed_status_refresh(self)  # type: ignore[arg-type]

    fake_win = _FakeWin()

    # 30 PROCESSING progress updates must NEVER compute SHA-256 or read checkpoints
    for step in range(30):
        proc_job = Job(
            id="job-prog",
            input_file="track.wav",
            output_dir="out",
            model_id="demucs.htdemucs_6s",
            status=JobStatus.PROCESSING,
            progress=float(step) / 30.0,
        )
        MainWindow._on_job_updated(fake_win, proc_job)  # type: ignore[arg-type]

    time.sleep(0.05)
    assert digest_threads == [], f"Progress updates triggered SHA-256 weight reads: {digest_threads}"

    # When job finishes, refresh runs off the Tk thread (worker thread id != main_tid) and schedules card update
    fake_win.queue_manager.is_running = False
    fin_job = Job(
        id="job-prog",
        input_file="track.wav",
        output_dir="out",
        model_id="demucs.htdemucs_6s",
        status=JobStatus.FINISHED,
        progress=1.0,
    )
    MainWindow._on_job_updated(fake_win, fin_job)  # type: ignore[arg-type]
    assert done_event.wait(timeout=5.0)
    assert len(digest_threads) >= 1
    assert all(tid != main_tid for tid in digest_threads), "SHA-256 verification ran on GUI thread instead of background!"
    assert any(fn == fake_win._update_model_card for fn, _ in scheduled_callbacks)
