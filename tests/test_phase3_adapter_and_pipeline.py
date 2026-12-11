from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import soundfile as sf
import soxr
import torch
import yaml
from pymss import MSSeparator
from pymss_core import get_model_from_config

from app.inference import audio_pipeline
from app.inference.adapters import (
    AdapterError,
    ModelCapabilities,
    ProgressCallback,
    PyMSSAdapter,
    RawSeparationOutput,
    ResolvedArtifacts,
)
from app.inference.adapters.base import resolve_stem_mapping
from app.inference.artifacts import ArtifactError, ArtifactStore
from app.inference.audio_pipeline import AudioPipeline, PipelineError
from app.inference.contracts import (
    PROTOCOL_VERSION,
    AdapterState,
    ArtifactPolicy,
    AudioExportFormat,
    ClippingPolicy,
    ConflictPolicy,
    DevicePolicy,
    ExportPolicy,
    InferenceDevice,
    LoadCommandPayload,
    SampleRateMode,
)
from app.inference.job_builder import JobPreparationService, recover_published_job_result
from app.inference.options import RoFormerOptions, TypedOptions
from app.inference.worker_process import ProgressStream, SessionState, _handle_load
from app.models.contracts import (
    SCHEMA_VERSION,
    ArtifactSpec,
    AudioContractSpec,
    DerivedOutputSpec,
    DeviceSupportSpec,
    IntegrityLevel,
    ModelPresetSpec,
    ModelSource,
    ModelSpec,
    ParameterFieldSpec,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_roformer_test_assets(base_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Creates a tiny deterministic real BSRoformer model checkpoint and YAML config for PyMSS."""
    torch.manual_seed(42)
    cfg_dict: dict[str, Any] = {
        "audio": {
            "chunk_size": 256,
            "hop_length": 8,
            "n_fft": 16,
            "win_length": 16,
            "sample_rate": 44100,
        },
        "model": {
            "dim": 16,
            "depth": 1,
            "time_transformer_depth": 1,
            "freq_transformer_depth": 1,
            "freqs_per_bands": [2, 2, 2, 3],
            "dim_head": 4,
            "heads": 2,
            "stft_n_fft": 16,
            "stft_hop_length": 8,
            "stft_win_length": 16,
            "num_stems": 1,
            "stereo": True,
            "flash_attn": False,
        },
        "training": {
            "instruments": ["vocals"],
            "target_instrument": "vocals",
        },
        "inference": {
            "chunk_size": 256,
            "num_overlap": 2,
            "dim_t": 32,
            "batch_size": 1,
        },
    }
    ckpt_path = base_dir / "tiny_bs_roformer.ckpt"
    cfg_path = base_dir / "tiny_bs_roformer.yaml"
    _ = cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")
    model, _ = get_model_from_config("bs_roformer", str(cfg_path))
    torch.save(model.state_dict(), ckpt_path)
    return ckpt_path, cfg_path, cfg_dict


def _make_roformer_spec(
    *,
    spec_id: str = "bs_roformer.test_tiny",
    source: ModelSource = ModelSource.BUILTIN,
    revision: str = "1.0.0",
    stems: tuple[str, ...] = ("vocals",),
    derived_outputs: tuple[DerivedOutputSpec, ...] = (
        DerivedOutputSpec(
            name="instrumental",
            operation="mixture_minus",
            sources=("vocals",),
            default_enabled=True,
        ),
    ),
    length_tolerance: int = 16,
    supported_channels: tuple[Any, ...] = ("mono", "stereo"),
    canonical_channels: int = 2,
    stereo_to_mono_policy: Any = "average",
    artifacts: tuple[ArtifactSpec, ...] | None = None,
    legacy_ids: tuple[str, ...] = (),
) -> ModelSpec:
    default_artifacts = artifacts or (
        ArtifactSpec(
            role="weights",
            filename="model.ckpt",
            size_bytes=10,
            sha256="a" * 64,
            provider="direct_url",
            urls=("https://example.invalid/model.ckpt",),
            required=True,
        ),
    )
    ch_lit: Any = canonical_channels
    return ModelSpec(
        schema_version=SCHEMA_VERSION,
        id=spec_id,
        revision=revision,
        name="Test Model",
        architecture="bs_roformer",
        backend_id="pymss_engine",
        source=source,
        integrity_level=IntegrityLevel.SHA256,
        stems=stems,
        derived_outputs=derived_outputs,
        audio_contract=AudioContractSpec(
            native_sample_rate=44100,
            canonical_channels=ch_lit,
            supported_channels=supported_channels,
            stereo_to_mono_policy=stereo_to_mono_policy,
            length_tolerance_samples=length_tolerance,
        ),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=MappingProxyType(
            {
                "chunk_preset": ParameterFieldSpec(
                    type="enum",
                    unit="preset",
                    default="auto",
                    enum=("auto", "small", "medium", "big", "huge"),
                ),
                "roformer_overlap": ParameterFieldSpec(
                    type="int",
                    unit="steps",
                    default=2,
                    min=1,
                    max=16,
                ),
            }
        ),
        presets=(
            ModelPresetSpec(
                id="balanced",
                label="Balanced",
                options=MappingProxyType({"chunk_preset": "big", "roformer_overlap": 2}),
            ),
        ),
        measured_benchmarks=(),
        artifacts=default_artifacts,
        legacy_ids=legacy_ids,
    )


class _DeterministicMockAdapter:
    """Mock BackendAdapter returning caller-defined outputs to isolate AudioPipeline transforms."""

    backend_id: str = "pymss_engine"
    supported_architectures: frozenset[str] = frozenset({"bs_roformer"})

    def __init__(self, transform_fn: Any) -> None:
        self._transform_fn: Any = transform_fn
        self.separate_calls: int = 0
        self.last_input: NDArray[np.float32] | None = None
        self.last_sample_rate: int | None = None

    def get_capabilities(self, spec: ModelSpec) -> ModelCapabilities:
        return ModelCapabilities(
            architecture=spec.architecture,
            stems=spec.stems,
            native_sample_rate=spec.audio_contract.native_sample_rate,
            canonical_channels=spec.audio_contract.canonical_channels,
            length_tolerance_samples=spec.audio_contract.length_tolerance_samples,
            supports_cpu=True,
            supports_cuda=True,
        )

    def validate(self, spec: ModelSpec, options: TypedOptions, artifacts: ResolvedArtifacts) -> None:
        _ = (spec, options, artifacts)

    def load(
        self,
        spec: ModelSpec,
        artifacts: ResolvedArtifacts,
        device: str,
        vram_limit_gb: float,
        load_options: TypedOptions,
        progress_cb: ProgressCallback,
    ) -> None:
        _ = (spec, artifacts, device, vram_limit_gb, load_options, progress_cb)

    def separate(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
        options: TypedOptions,
        progress_cb: ProgressCallback,
    ) -> RawSeparationOutput:
        _ = (options, progress_cb)
        self.separate_calls += 1
        self.last_input = audio.copy()
        self.last_sample_rate = sample_rate
        return cast(RawSeparationOutput, self._transform_fn(audio, sample_rate))

    def unload(self) -> None:
        pass


def test_phase3a_bs_roformer_adapter_1to1_equivalence_and_lifecycle(tmp_path: Path) -> None:
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    ckpt_path, cfg_path, _ = _build_roformer_test_assets(assets_dir)

    ckpt_bytes = ckpt_path.read_bytes()
    cfg_bytes = cfg_path.read_bytes()
    spec = _make_roformer_spec(
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename=ckpt_path.name,
                size_bytes=len(ckpt_bytes),
                sha256=_sha256_bytes(ckpt_bytes),
                provider="direct_url",
                urls=(),
            ),
            ArtifactSpec(
                role="config",
                filename=cfg_path.name,
                size_bytes=len(cfg_bytes),
                sha256=_sha256_bytes(cfg_bytes),
                provider="direct_url",
                urls=(),
            ),
        )
    )
    resolved = ResolvedArtifacts(
        files_by_role={"weights": (ckpt_path,), "config": (cfg_path,)},
        primary_weights=ckpt_path,
        config_file=cfg_path,
    )

    # Create 44.1 kHz stereo reference WAV
    rng = np.random.default_rng(123)
    mix = (rng.standard_normal((512, 2)) * 0.25).astype(np.float32)
    in_wav = tmp_path / "ref_44k.wav"
    sf.write(in_wav, mix, 44100, subtype="FLOAT")
    mix_decoded, sr_decoded = sf.read(in_wav, dtype="float32", always_2d=True)
    assert sr_decoded == 44100

    # Reference output directly via PyMSS MSSeparator
    ref_sep = MSSeparator(
        model_type="bs_roformer",
        model_path=str(ckpt_path),
        config_path=str(cfg_path),
        device="cpu",
        inference_params={"use_amp": False, "normalize": False, "standardize": False, "batch_size": 1},
    )
    try:
        ref_res = ref_sep.separate(np.ascontiguousarray(mix_decoded.T, dtype=np.float32), pbar=False, stems=["vocals"])
        ref_vocals = np.asarray(ref_res["vocals"], dtype=np.float32)
    finally:
        ref_sep.close()
    ref_instrumental = (mix_decoded - ref_vocals).astype(np.float32)

    # Adapter + AudioPipeline output (WAV 32-bit float, 1:1 no resampling)
    adapter = PyMSSAdapter()
    assert adapter.state == AdapterState.UNLOADED
    opts = RoFormerOptions(chunk_preset="big", roformer_overlap=2)
    adapter.validate(spec, opts, resolved)
    adapter.load(spec, resolved, "cpu", 0.0, opts, lambda _s, _p, _t: None)
    assert adapter.state == AdapterState.READY

    snap = JobPreparationService().prepare_snapshot(
        input_file=in_wav,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        device_policy=DevicePolicy(requested_device=InferenceDevice.CPU),
        export_policy=ExportPolicy(
            format=AudioExportFormat.WAV_32_FLOAT,
            sample_rate_mode=SampleRateMode.MODEL_NATIVE,
            conflict_policy=ConflictPolicy.NEW_RUN_DIR,
            clipping_policy=ClippingPolicy.WARN_ONLY,
        ),
        base_output_dir=tmp_path / "out_3a",
    )
    resolved_opts, prec = adapter.resolve_runtime_options(opts)
    res = AudioPipeline().run(
        snapshot=snap,
        adapter=adapter,
        typed_options=opts,
        resolved_options=resolved_opts,
        resolved_device="cpu",
        precision=prec,
        seed=None,
        backend_runtime_version="0.1.5",
        progress_cb=lambda _s, _p, _t: None,
    )

    out_vocals, _ = sf.read(Path(res.output_dir) / f"{snap.output_policy.safe_track_stem}_vocals.wav", dtype="float32", always_2d=True)
    out_instr, _ = sf.read(Path(res.output_dir) / f"{snap.output_policy.safe_track_stem}_instrumental.wav", dtype="float32", always_2d=True)
    assert float(np.max(np.abs(out_vocals - ref_vocals))) <= 1e-6
    assert float(np.max(np.abs(out_instr - ref_instrumental))) <= 1e-6

    # Silence and degenerate non-zero DC inputs on real BsRoformerAdapter
    silence = np.zeros((300, 2), dtype=np.float32)
    sil_out = adapter.separate(silence, 44100, opts, lambda _s, _p, _t: None)
    assert np.all(np.isfinite(sil_out.stems["vocals"]))
    assert float(np.max(np.abs(sil_out.stems["vocals"]))) == 0.0

    dc_const = np.full((300, 2), 0.25, dtype=np.float32)
    dc_out = adapter.separate(dc_const, 44100, opts, lambda _s, _p, _t: None)
    assert np.all(np.isfinite(dc_out.stems["vocals"]))
    assert dc_out.stems["vocals"].shape == (300, 2)

    # Partial load cleanup -> stays UNLOADED
    bad_artifacts = ResolvedArtifacts(
        files_by_role={"weights": (tmp_path / "missing.ckpt",), "config": (cfg_path,)},
        primary_weights=tmp_path / "missing.ckpt",
        config_file=cfg_path,
    )
    with pytest.raises((FileNotFoundError, AdapterError, OSError)):
        adapter.load(spec, bad_artifacts, "cpu", 0.0, opts, lambda _s, _p, _t: None)
    assert adapter.state == AdapterState.UNLOADED

    # Poisoned state on runtime failure + idempotent unload
    adapter.load(spec, resolved, "cpu", 0.0, opts, lambda _s, _p, _t: None)
    assert adapter._sep is not None  # pyright: ignore[reportPrivateUsage]
    adapter._sep.separate = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))  # type: ignore[method-assign]
    with pytest.raises(AdapterError) as exc_oom:
        _ = adapter.separate(mix_decoded[:256], 44100, opts, lambda _s, _p, _t: None)
    assert exc_oom.value.code == "CUDA_OOM"
    assert adapter.state == AdapterState.POISONED
    with pytest.raises(AdapterError) as exc_poison:
        _ = adapter.separate(mix_decoded[:256], 44100, opts, lambda _s, _p, _t: None)
    assert exc_poison.value.code == "ADAPTER_POISONED"
    # Tapering / poison / unsafe local pickle rejection
    unsafe_ckpt = tmp_path / "unsafe_pickle.ckpt"
    torch.save({"custom": slice(1, 2)}, unsafe_ckpt)  # non-tensor Python object or arbitrary global; test custom class:
    local_unsafe_spec = _make_roformer_spec(
        spec_id="local.unsafe-pickle-test",
        source=ModelSource.LOCAL,
        revision="local-deadbeef1234",
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename="unsafe_pickle.ckpt",
                size_bytes=unsafe_ckpt.stat().st_size,
                sha256=_sha256_bytes(unsafe_ckpt.read_bytes()),
                provider="local_file",
            ),
        ),
    )
    unsafe_artifacts = ResolvedArtifacts(
        files_by_role={"weights": (unsafe_ckpt,), "config": (cfg_path,)},
        primary_weights=unsafe_ckpt,
        config_file=cfg_path,
    )
    with pytest.raises(AdapterError) as exc_pickle:
        adapter.load(local_unsafe_spec, unsafe_artifacts, "cpu", 0.0, opts, lambda _s, _p, _t: None)
    assert exc_pickle.value.code == "UNSAFE_CHECKPOINT_PICKLE"
    assert adapter.state == AdapterState.UNLOADED

    adapter.unload()
    adapter.unload()
    assert adapter.state == AdapterState.UNLOADED


def test_phase3b_derived_outputs_independent_formula_and_instrumental_complement(tmp_path: Path) -> None:
    # 1. Exact formula check against independently precomputed expectation (NO tautological y + residual == mix check)
    mix_data = np.array([[0.6, -0.4], [-0.4, 0.2], [0.25, 0.75]], dtype=np.float32)
    stem_y = np.array([[0.2, -0.1], [-0.1, 0.05], [0.05, 0.25]], dtype=np.float32)
    expected_residual = np.array([[0.4, -0.3], [-0.3, 0.15], [0.2, 0.5]], dtype=np.float32)

    in_wav = tmp_path / "formula.wav"
    sf.write(in_wav, mix_data, 44100, subtype="FLOAT")

    spec = _make_roformer_spec()
    adapter = _DeterministicMockAdapter(
        lambda _a, sr: RawSeparationOutput(stems={"vocals": stem_y.copy()}, actual_sample_rate=sr)
    )
    snap = JobPreparationService().prepare_snapshot(
        input_file=in_wav,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        base_output_dir=tmp_path / "out_formula",
    )
    res = AudioPipeline().run(
        snapshot=snap,
        adapter=adapter,
        typed_options=RoFormerOptions(chunk_preset="big", roformer_overlap=2),
        resolved_options={"chunk_preset": "big", "roformer_overlap": 2},
        resolved_device="cpu",
        precision="fp32",
        seed=None,
        backend_runtime_version="1.0.0",
        progress_cb=lambda _s, _p, _t: None,
    )
    instr_out, _ = sf.read(Path(res.output_dir) / f"{snap.output_policy.safe_track_stem}_instrumental.wav", dtype="float32", always_2d=True)
    assert float(np.max(np.abs(instr_out - expected_residual))) <= 1e-6

    # 2. Target 'instrumental' model produces non-colliding 'vocals_complement'
    comp_spec = _make_roformer_spec(
        spec_id="bs_roformer.instrumental_target",
        stems=("instrumental",),
        derived_outputs=(
            DerivedOutputSpec(
                name="vocals_complement",
                operation="mixture_minus",
                sources=("instrumental",),
                default_enabled=True,
            ),
        ),
    )
    comp_adapter = _DeterministicMockAdapter(
        lambda _a, sr: RawSeparationOutput(stems={"instrumental": expected_residual.copy()}, actual_sample_rate=sr)
    )
    snap_comp = JobPreparationService().prepare_snapshot(
        input_file=in_wav,
        model_spec=comp_spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        base_output_dir=tmp_path / "out_comp",
    )
    res_comp = AudioPipeline().run(
        snapshot=snap_comp,
        adapter=comp_adapter,
        typed_options=RoFormerOptions(chunk_preset="big", roformer_overlap=2),
        resolved_options={"chunk_preset": "big", "roformer_overlap": 2},
        resolved_device="cpu",
        precision="fp32",
        seed=None,
        backend_runtime_version="1.0.0",
        progress_cb=lambda _s, _p, _t: None,
    )
    by_stem = {f.stem: f for f in res_comp.created_files}
    assert set(by_stem.keys()) == {"instrumental", "vocals_complement"}
    assert by_stem["instrumental"].kind == "stem"
    assert by_stem["vocals_complement"].kind == "derived"
    comp_audio, _ = sf.read(by_stem["vocals_complement"].path, dtype="float32", always_2d=True)
    assert float(np.max(np.abs(comp_audio - stem_y))) <= 1e-6


def test_phase3b_audio_pipeline_transforms_resampling_mono_boundaries_and_clipping(tmp_path: Path) -> None:
    opts = RoFormerOptions(chunk_preset="big", roformer_overlap=2)
    resolved_opts: dict[str, int | float | bool | str | None] = {"chunk_preset": "big", "roformer_overlap": 2}

    # 1) 48 kHz mono sine wave + 48 kHz -> 44.1 kHz -> 48 kHz roundtrip with known 440 Hz tone
    sr_in = 48000
    n_samples = 24017  # non-multiple of hop_length & ~0.5s
    t = np.arange(n_samples, dtype=np.float32) / float(sr_in)
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    in_48k_mono = tmp_path / "tone_48k_mono.wav"
    sf.write(in_48k_mono, tone, sr_in, subtype="FLOAT")

    spec = _make_roformer_spec(length_tolerance=8)
    # Mock returns 70% of model input plus +3 samples at tail to exercise tail trim + SR back-conversion + mono downmix
    def _scale_with_tail(audio: NDArray[np.float32], sr: int) -> RawSeparationOutput:
        assert sr == 44100
        assert audio.shape[1] == 2
        scaled = (audio * np.float32(0.7)).astype(np.float32)
        with_tail = np.vstack([scaled, np.zeros((3, 2), dtype=np.float32)])
        return RawSeparationOutput(stems={"vocals": with_tail}, actual_sample_rate=sr)

    adapter = _DeterministicMockAdapter(_scale_with_tail)
    snap = JobPreparationService().prepare_snapshot(
        input_file=in_48k_mono,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        export_policy=ExportPolicy(
            format=AudioExportFormat.WAV_32_FLOAT,
            sample_rate_mode=SampleRateMode.SOURCE,
            conflict_policy=ConflictPolicy.NEW_RUN_DIR,
            clipping_policy=ClippingPolicy.WARN_ONLY,
        ),
        base_output_dir=tmp_path / "out_48k",
    )
    res = AudioPipeline().run(
        snapshot=snap,
        adapter=adapter,
        typed_options=opts,
        resolved_options=resolved_opts,
        resolved_device="cpu",
        precision="fp32",
        seed=None,
        backend_runtime_version="1.0.0",
        progress_cb=lambda _s, _p, _t: None,
    )
    assert res.source_sample_rate == 48000
    assert res.processing_sample_rate == 44100
    assert res.export_sample_rate == 48000
    assert any("Aligned tail" in w for w in res.warnings)

    vocals_48k, sr_out = sf.read(Path(res.output_dir) / f"{snap.output_policy.safe_track_stem}_vocals.wav", dtype="float32", always_2d=True)
    assert sr_out == 48000
    assert vocals_48k.shape == (n_samples, 1)  # Restored exact mono sample count
    # Verify signal retains 440 Hz amplitude ~0.35 (0.5 * 0.7) cleanly (ignores minor boundary edge ringing)
    rms_ratio = float(np.sqrt(np.mean(vocals_48k[500:-500, 0] ** 2)) / np.sqrt(np.mean(tone[500:-500] ** 2)))
    assert abs(rms_ratio - 0.7) < 0.02

    # 2) Non-zero constant DC + Linear Attenuation (peak > 1.0 scaled uniformly by 0.99 / max_peak)
    dc_wave = np.full((1000, 2), 0.25, dtype=np.float32)
    in_dc = tmp_path / "dc.wav"
    sf.write(in_dc, dc_wave, 44100, subtype="FLOAT")

    def _loud_output(_audio: NDArray[np.float32], sr: int) -> RawSeparationOutput:
        # Stem peak = 1.5 -> complement = 0.25 - 1.5 = -1.25 -> global max_peak = 1.5
        out = np.full((1000, 2), 1.5, dtype=np.float32)
        out[:, 1] = 0.75  # verify channels are NOT swapped
        return RawSeparationOutput(stems={"vocals": out}, actual_sample_rate=sr)

    snap_atten = JobPreparationService().prepare_snapshot(
        input_file=in_dc,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        export_policy=ExportPolicy(clipping_policy=ClippingPolicy.LINEAR_ATTENUATE),
        base_output_dir=tmp_path / "out_atten",
    )
    res_atten = AudioPipeline().run(
        snapshot=snap_atten,
        adapter=_DeterministicMockAdapter(_loud_output),
        typed_options=opts,
        resolved_options=resolved_opts,
        resolved_device="cpu",
        precision="fp32",
        seed=None,
        backend_runtime_version="1.0.0",
        progress_cb=lambda _s, _p, _t: None,
    )
    assert abs(res_atten.attenuation_factor - (0.99 / 1.5)) <= 1e-6
    voc_atten, _ = sf.read(Path(res_atten.output_dir) / f"{snap_atten.output_policy.safe_track_stem}_vocals.wav", dtype="float32", always_2d=True)
    assert abs(float(voc_atten[0, 0]) - 0.99) <= 1e-5
    assert abs(float(voc_atten[0, 1]) - (0.75 * (0.99 / 1.5))) <= 1e-5

    # 3) Output exceeding length tolerance is rejected with OUTPUT_LENGTH_MISMATCH
    bad_len_adapter = _DeterministicMockAdapter(
        lambda a, sr: RawSeparationOutput(stems={"vocals": np.zeros((a.shape[0] + 50, 2), dtype=np.float32)}, actual_sample_rate=sr)
    )
    with pytest.raises(PipelineError) as exc_len:
        _ = AudioPipeline().run(
            snapshot=JobPreparationService().prepare_snapshot(
                input_file=in_dc,
                model_spec=spec,
                raw_options={"chunk_preset": "big", "roformer_overlap": 2},
                base_output_dir=tmp_path / "out_badlen",
            ),
            adapter=bad_len_adapter,
            typed_options=opts,
            resolved_options=resolved_opts,
            resolved_device="cpu",
            precision="fp32",
            seed=None,
            backend_runtime_version="1.0.0",
            progress_cb=lambda _s, _p, _t: None,
        )
    assert exc_len.value.code == "OUTPUT_LENGTH_MISMATCH"


def test_phase3b_skip_if_compatible_and_publish_rollback(tmp_path: Path) -> None:
    wav_in = tmp_path / "song.wav"
    sf.write(wav_in, np.full((1024, 2), 0.1, dtype=np.float32), 44100, subtype="FLOAT")
    base_out = tmp_path / "out_skip"
    spec = _make_roformer_spec()
    opts = RoFormerOptions(chunk_preset="big", roformer_overlap=2)
    resolved_opts: dict[str, int | float | bool | str | None] = {"chunk_preset": "big", "roformer_overlap": 2}

    adapter = _DeterministicMockAdapter(
        lambda a, sr: RawSeparationOutput(stems={"vocals": (a * np.float32(0.5)).astype(np.float32)}, actual_sample_rate=sr)
    )
    prep = JobPreparationService()
    pipeline = AudioPipeline()

    # 1. Crash BEFORE commit point -> target_dir must NOT exist and staging cleaned up
    snap_crash = prep.prepare_snapshot(
        input_file=wav_in,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        base_output_dir=base_out,
    )
    with pytest.raises(RuntimeError):
        _ = pipeline.run(
            snapshot=snap_crash,
            adapter=adapter,
            typed_options=opts,
            resolved_options=resolved_opts,
            resolved_device="cpu",
            precision="fp32",
            seed=None,
            backend_runtime_version="1.0.0",
            progress_cb=lambda _s, _p, _t: None,
            before_commit_hook=lambda _sdir: (_ for _ in ()).throw(RuntimeError("Simulated crash before os.replace")),
        )
    assert not Path(snap_crash.output_policy.target_dir).exists()
    assert not (base_out / f".staging-{snap_crash.job_id}").exists()
    assert recover_published_job_result(snap_crash) is None
    assert adapter.separate_calls == 1

    # 2. Run first WAV_32_FLOAT job cleanly
    snap_wav = prep.prepare_snapshot(
        input_file=wav_in,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        export_policy=ExportPolicy(format=AudioExportFormat.WAV_32_FLOAT, conflict_policy=ConflictPolicy.SKIP_IF_COMPATIBLE),
        base_output_dir=base_out,
    )
    res_wav = pipeline.run(
        snapshot=snap_wav,
        adapter=adapter,
        typed_options=opts,
        resolved_options=resolved_opts,
        resolved_device="cpu",
        precision="fp32",
        seed=None,
        backend_runtime_version="1.0.0",
        progress_cb=lambda _s, _p, _t: None,
    )
    assert adapter.separate_calls == 2
    assert not res_wav.skipped_existing

    # 3. Different export format (FLAC vs WAV_32_FLOAT) MUST NOT skip
    snap_flac = prep.prepare_snapshot(
        input_file=wav_in,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        export_policy=ExportPolicy(format=AudioExportFormat.FLAC, conflict_policy=ConflictPolicy.SKIP_IF_COMPATIBLE),
        base_output_dir=base_out,
    )
    res_flac = pipeline.run(
        snapshot=snap_flac,
        adapter=adapter,
        typed_options=opts,
        resolved_options=resolved_opts,
        resolved_device="cpu",
        precision="fp32",
        seed=None,
        backend_runtime_version="1.0.0",
        progress_cb=lambda _s, _p, _t: None,
    )
    assert not res_flac.skipped_existing
    assert adapter.separate_calls == 3

    # 4. Matching WAV_32_FLOAT with SKIP_IF_COMPATIBLE MUST reuse existing set without calling adapter.separate
    snap_wav2 = prep.prepare_snapshot(
        input_file=wav_in,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        export_policy=ExportPolicy(format=AudioExportFormat.WAV_32_FLOAT, conflict_policy=ConflictPolicy.SKIP_IF_COMPATIBLE),
        base_output_dir=base_out,
    )
    res_reused = pipeline.run(
        snapshot=snap_wav2,
        adapter=adapter,
        typed_options=opts,
        resolved_options=resolved_opts,
        resolved_device="cpu",
        precision="fp32",
        seed=None,
        backend_runtime_version="1.0.0",
        progress_cb=lambda _s, _p, _t: None,
    )
    assert adapter.separate_calls == 3  # separate NOT called!
    assert res_reused.skipped_existing is True
    assert res_reused.reused_from_job_id == snap_wav.job_id
    assert res_reused.created_files == ()
    assert len(res_reused.existing_files) == 2


def test_phase3b_artifact_store_download_offline_legacy_and_local_reference(tmp_path: Path) -> None:
    payload = b"WEIGHTS_BYTES_V1"
    cfg_payload = b"model: {}\n"
    spec = _make_roformer_spec(
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename="model.ckpt",
                size_bytes=len(payload),
                sha256=_sha256_bytes(payload),
                provider="direct_url",
                urls=("https://example.invalid/model.ckpt",),
            ),
            ArtifactSpec(
                role="config",
                filename="config.yaml",
                size_bytes=len(cfg_payload),
                sha256=_sha256_bytes(cfg_payload),
                provider="direct_url",
                urls=("https://example.invalid/config.yaml",),
            ),
        )
    )

    download_calls: list[str] = []

    def _fake_download(urls: Any, dest_part: Path, _cb: Any) -> None:
        download_calls.append(urls[0])
        dest_part.parent.mkdir(parents=True, exist_ok=True)
        if urls[0].endswith("model.ckpt"):
            _ = dest_part.write_bytes(payload)
        else:
            _ = dest_part.write_bytes(cfg_payload)

    managed = tmp_path / "managed"
    legacy = tmp_path / "legacy"
    store = ArtifactStore(managed, legacy_cache_dirs=(legacy,), downloader=_fake_download)

    # 1. Offline mode fails without calling downloader when nothing is cached
    with pytest.raises(ArtifactError) as exc_off:
        _ = store.resolve(spec, offline_mode=True)
    assert exc_off.value.code == "ARTIFACT_OFFLINE_MISSING"
    assert download_calls == []

    # 2. Online download stages into .partial, verifies sha256, commits .ready.json
    resolved = store.resolve(spec, offline_mode=False)
    assert resolved.primary_weights.read_bytes() == payload
    assert resolved.config_file is not None and resolved.config_file.read_bytes() == cfg_payload
    assert len(download_calls) == 2
    assert (managed / spec.backend_id / spec.id / spec.revision / ".ready.json").is_file()

    # 3. Corrupted managed weights -> re-downloaded cleanly online
    _ = resolved.primary_weights.write_bytes(b"CORRUPTED")
    resolved_again = store.resolve(spec, offline_mode=False)
    assert resolved_again.primary_weights.read_bytes() == payload
    assert len(download_calls) == 3

    # 4. Legacy cache mismatch is NOT deleted; exact match IS used in offline mode
    legacy_dir = legacy / spec.id
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_w = legacy_dir / "model.ckpt"
    legacy_c = legacy_dir / "config.yaml"
    _ = legacy_w.write_bytes(b"WRONG_LEGACY")
    _ = legacy_c.write_bytes(cfg_payload)

    managed2 = tmp_path / "managed2"
    store2 = ArtifactStore(managed2, legacy_cache_dirs=(legacy,), downloader=_fake_download)
    with pytest.raises(ArtifactError):
        _ = store2.resolve(spec, offline_mode=True)
    assert legacy_w.read_bytes() == b"WRONG_LEGACY"  # Legacy file untouched!

    _ = legacy_w.write_bytes(payload)
    resolved_legacy = store2.resolve(spec, offline_mode=True)
    assert resolved_legacy.primary_weights.resolve() == legacy_w.resolve()

    # 5. Local reference model copies & hashes copied bytes before publish, rejecting tampered source without deleting it
    user_weights = tmp_path / "user_custom.ckpt"
    _ = user_weights.write_bytes(payload)
    local_spec = _make_roformer_spec(
        spec_id="local.custom-roformer-1234",
        source=ModelSource.LOCAL,
        revision=f"local-{_sha256_bytes(payload)[:12]}",
        artifacts=(
            ArtifactSpec(
                role="weights",
                filename="user_custom.ckpt",
                size_bytes=len(payload),
                sha256=_sha256_bytes(payload),
                provider="local_file",
                urls=(user_weights.as_uri(),),
            ),
        ),
    )
    resolved_local = store2.resolve(local_spec, offline_mode=True)
    assert resolved_local.primary_weights != user_weights  # Points to verified copy inside store
    assert resolved_local.primary_weights.read_bytes() == payload

    # Now tamper user file -> BOTH existing store (repeat run) and fresh store catch LOCAL_ARTIFACT_MODIFIED without deleting user file
    _ = user_weights.write_bytes(b"TAMPERED_USER_BYTES_SIZE")
    with pytest.raises(ArtifactError) as exc_local_repeat:
        _ = store2.resolve(local_spec, offline_mode=True)
    assert exc_local_repeat.value.code == "LOCAL_ARTIFACT_MODIFIED"

    store3 = ArtifactStore(tmp_path / "managed3", legacy_cache_dirs=(), downloader=_fake_download)
    with pytest.raises(ArtifactError) as exc_local:
        _ = store3.resolve(local_spec, offline_mode=True)
    assert exc_local.value.code == "LOCAL_ARTIFACT_MODIFIED"
    assert user_weights.exists()  # User source file never deleted!


def test_phase3_small_big_auto_history_independence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces Small -> Big -> Auto on one adapter and verifies bit-exact parity with fresh instances."""
    assets_dir = tmp_path / "assets_hist"
    assets_dir.mkdir()
    ckpt_path, cfg_path, cfg_obj = _build_roformer_test_assets(assets_dir)
    # Use classic 512 hop / 588800 native chunk_size in config so Big=588800 vs Small=352768
    cfg_raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg_raw["audio"]["hop_length"] = 512
    cfg_raw["audio"]["chunk_size"] = 588800
    cfg_raw["model"]["stft_hop_length"] = 512
    cfg_raw["inference"]["chunk_size"] = 588800
    cfg_raw["inference"]["dim_t"] = 588800 // 512
    _ = cfg_path.write_text(yaml.safe_dump(cfg_raw, sort_keys=False), encoding="utf-8")
    _ = cfg_obj

    spec = _make_roformer_spec(
        artifacts=(
            ArtifactSpec(role="weights", filename=ckpt_path.name, size_bytes=ckpt_path.stat().st_size, sha256=_sha256_bytes(ckpt_path.read_bytes()), provider="direct_url"),
            ArtifactSpec(role="config", filename=cfg_path.name, size_bytes=cfg_path.stat().st_size, sha256=_sha256_bytes(cfg_path.read_bytes()), provider="direct_url"),
        )
    )
    resolved = ResolvedArtifacts(
        files_by_role={"weights": (ckpt_path,), "config": (cfg_path,)},
        primary_weights=ckpt_path,
        config_file=cfg_path,
    )

    recorded_chunks: list[int] = []

    def _spy_separate(self_sep: Any, mix: np.ndarray, **_kwargs: Any) -> dict[str, np.ndarray]:
        c_val = int(self_sep.config.audio.chunk_size)
        recorded_chunks.append(c_val)
        # Deterministic output dependent on effective chunk_size so any leak shows up in audio too
        out = (mix.T * np.float32(c_val / 1_000_000.0)).astype(np.float32)
        return {"vocals": out}

    monkeypatch.setattr(MSSeparator, "separate", _spy_separate)
    audio = np.full((640, 2), 0.2, dtype=np.float32)

    reused_adapter = PyMSSAdapter()
    reused_adapter.load(spec, resolved, "cpu", 0.0, RoFormerOptions("auto", 2), lambda _s, _p, _t: None)

    opts_small = RoFormerOptions(chunk_preset="small", roformer_overlap=2)
    opts_big = RoFormerOptions(chunk_preset="big", roformer_overlap=2)
    opts_auto = RoFormerOptions(chunk_preset="auto", roformer_overlap=2)

    # Big BEFORE Small == 588800
    res_big_before, _ = reused_adapter.resolve_runtime_options(opts_big)
    assert res_big_before["effective_chunk_size"] == 588800

    seq_outs: list[np.ndarray] = []
    for opt in (opts_small, opts_big, opts_auto):
        raw = reused_adapter.separate(audio, 44100, opt, lambda _s, _p, _t: None)
        seq_outs.append(raw.stems["vocals"])

    # Big AFTER Small MUST still be 588800 (base_config never mutated!)
    res_big_after, _ = reused_adapter.resolve_runtime_options(opts_big)
    assert res_big_after["effective_chunk_size"] == 588800
    assert recorded_chunks[:3] == [352768, 588800, 588800]

    # Compare against 3 completely fresh adapter instances
    fresh_outs: list[np.ndarray] = []
    for opt in (opts_small, opts_big, opts_auto):
        fresh = PyMSSAdapter()
        fresh.load(spec, resolved, "cpu", 0.0, opt, lambda _s, _p, _t: None)
        fresh_outs.append(fresh.separate(audio, 44100, opt, lambda _s, _p, _t: None).stems["vocals"])
        fresh.unload()

    for reused_arr, fresh_arr in zip(seq_outs, fresh_outs, strict=True):
        assert float(np.max(np.abs(reused_arr - fresh_arr))) == 0.0
    assert recorded_chunks[3:] == recorded_chunks[:3]


def test_phase3_reject_arbitrary_stem_rename_and_allow_explicit_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets_dir = tmp_path / "assets_stems"
    assets_dir.mkdir()
    ckpt_path, cfg_path, _ = _build_roformer_test_assets(assets_dir)
    spec = _make_roformer_spec(
        stems=("vocals",),
        artifacts=(
            ArtifactSpec(role="weights", filename=ckpt_path.name, size_bytes=ckpt_path.stat().st_size, sha256=_sha256_bytes(ckpt_path.read_bytes()), provider="direct_url"),
            ArtifactSpec(role="config", filename=cfg_path.name, size_bytes=cfg_path.stat().st_size, sha256=_sha256_bytes(cfg_path.read_bytes()), provider="direct_url"),
        ),
    )
    resolved = ResolvedArtifacts(
        files_by_role={"weights": (ckpt_path,), "config": (cfg_path,)},
        primary_weights=ckpt_path,
        config_file=cfg_path,
    )
    opts = RoFormerOptions(chunk_preset="big", roformer_overlap=2)

    # 1. Runtime res_dict returns unexpected 'drums' when spec expects 'vocals' -> must fail STEM_SET_MISMATCH (no rename)
    adapter = PyMSSAdapter()
    adapter.load(spec, resolved, "cpu", 0.0, opts, lambda _s, _p, _t: None)
    monkeypatch.setattr(
        MSSeparator,
        "separate",
        lambda _self, mix, **_kw: {"drums": mix.T},
    )
    with pytest.raises(AdapterError) as exc_sep:
        _ = adapter.separate(np.full((300, 2), 0.1, dtype=np.float32), 44100, opts, lambda _s, _p, _t: None)
    assert exc_sep.value.code == "STEM_SET_MISMATCH"

    # Explicit negative test: 'dry' is NOT an alias for 'reverb'
    with pytest.raises(AdapterError) as exc_dry_reverb:
        _ = resolve_stem_mapping(("reverb",), ("dry",))
    assert exc_dry_reverb.value.code == "STEM_SET_MISMATCH"

    # 2. Config YAML declaring mismatched target_instrument='drums' fails immediately at load()
    bad_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    bad_cfg["training"]["instruments"] = ["drums"]
    bad_cfg["training"]["target_instrument"] = "drums"
    bad_cfg_path = assets_dir / "bad_target.yaml"
    _ = bad_cfg_path.write_text(yaml.safe_dump(bad_cfg, sort_keys=False), encoding="utf-8")
    adapter_bad = PyMSSAdapter()
    with pytest.raises(AdapterError) as exc_load:
        adapter_bad.load(
            spec,
            ResolvedArtifacts(files_by_role={"weights": (ckpt_path,), "config": (bad_cfg_path,)}, primary_weights=ckpt_path, config_file=bad_cfg_path),
            "cpu",
            0.0,
            opts,
            lambda _s, _p, _t: None,
        )
    assert exc_load.value.code == "STEM_SET_MISMATCH"
    assert adapter_bad.state == AdapterState.UNLOADED

    # 3. Explicit alias ('Vocals' -> 'vocals') works cleanly
    alias_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    alias_cfg["training"]["instruments"] = ["Vocals"]
    alias_cfg["training"]["target_instrument"] = "Vocals"
    alias_cfg_path = assets_dir / "alias_target.yaml"
    _ = alias_cfg_path.write_text(yaml.safe_dump(alias_cfg, sort_keys=False), encoding="utf-8")
    adapter_ok = PyMSSAdapter()
    adapter_ok.load(
        spec,
        ResolvedArtifacts(files_by_role={"weights": (ckpt_path,), "config": (alias_cfg_path,)}, primary_weights=ckpt_path, config_file=alias_cfg_path),
        "cpu",
        0.0,
        opts,
        lambda _s, _p, _t: None,
    )
    monkeypatch.setattr(
        MSSeparator,
        "separate",
        lambda _self, mix, **_kw: {"Vocals": mix.T},
    )
    out = adapter_ok.separate(np.full((300, 2), 0.1, dtype=np.float32), 44100, opts, lambda _s, _p, _t: None)
    assert set(out.stems.keys()) == {"vocals"}


def test_phase3_resampler_mandatory_soxr_and_compat_digest_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav_48k = tmp_path / "in_48k.wav"
    sf.write(wav_48k, np.full((2400, 2), 0.15, dtype=np.float32), 48000, subtype="FLOAT")

    spec = _make_roformer_spec()
    opts = RoFormerOptions(chunk_preset="big", roformer_overlap=2)
    resolved_opts: dict[str, int | float | bool | str | None] = {"chunk_preset": "big", "roformer_overlap": 2}
    base_out = tmp_path / "out_resampler"
    adapter = _DeterministicMockAdapter(
        lambda a, sr: RawSeparationOutput(stems={"vocals": (a * np.float32(0.5)).astype(np.float32)}, actual_sample_rate=sr)
    )
    prep = JobPreparationService()
    pipeline = AudioPipeline()

    # 1. Run with real soxr -> manifest & result include exact resampler identity + version
    snap1 = prep.prepare_snapshot(
        input_file=wav_48k,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        export_policy=ExportPolicy(conflict_policy=ConflictPolicy.SKIP_IF_COMPATIBLE),
        base_output_dir=base_out,
    )
    res1 = pipeline.run(
        snapshot=snap1,
        adapter=adapter,
        typed_options=opts,
        resolved_options=resolved_opts,
        resolved_device="cpu",
        precision="fp32",
        seed=None,
        backend_runtime_version="1.0.0",
        progress_cb=lambda _s, _p, _t: None,
    )
    expected_resampler = f"soxr=={soxr.__version__}:HQ"
    assert res1.resolved_options["resampler"] == expected_resampler
    manifest_data = json.loads(Path(res1.manifest_path).read_text(encoding="utf-8"))
    assert manifest_data["resolved_options"]["resampler"] == expected_resampler
    assert adapter.separate_calls == 1

    # 2. Different resampler version/mode invalidates SKIP_IF_COMPATIBLE (re-runs instead of reusing!)
    monkeypatch.setattr(audio_pipeline, "get_resampler_identity", lambda: "soxr==9.9.9:VHQ")
    snap2 = prep.prepare_snapshot(
        input_file=wav_48k,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        export_policy=ExportPolicy(conflict_policy=ConflictPolicy.SKIP_IF_COMPATIBLE),
        base_output_dir=base_out,
    )
    res2 = pipeline.run(
        snapshot=snap2,
        adapter=adapter,
        typed_options=opts,
        resolved_options=resolved_opts,
        resolved_device="cpu",
        precision="fp32",
        seed=None,
        backend_runtime_version="1.0.0",
        progress_cb=lambda _s, _p, _t: None,
    )
    assert not res2.skipped_existing
    assert adapter.separate_calls == 2

    # 3. Missing soxr raises explicit RESAMPLER_UNAVAILABLE (no silent torchaudio fallback)
    monkeypatch.undo()
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "soxr" else orig_find_spec(name))
    snap3 = prep.prepare_snapshot(
        input_file=wav_48k,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        base_output_dir=base_out,
    )
    with pytest.raises(PipelineError) as exc_no_soxr:
        _ = pipeline.run(
            snapshot=snap3,
            adapter=adapter,
            typed_options=opts,
            resolved_options=resolved_opts,
            resolved_device="cpu",
            precision="fp32",
            seed=None,
            backend_runtime_version="1.0.0",
            progress_cb=lambda _s, _p, _t: None,
        )
    assert exc_no_soxr.value.code == "RESAMPLER_UNAVAILABLE"


def test_phase3_precision_enforcement_and_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets_dir = tmp_path / "assets_prec"
    assets_dir.mkdir()
    ckpt_path, cfg_path, _ = _build_roformer_test_assets(assets_dir)
    ckpt_bytes = ckpt_path.read_bytes()
    cfg_bytes = cfg_path.read_bytes()

    legacy_root = tmp_path / "legacy"
    spec_id = "bs_roformer.prec_test"
    spec = _make_roformer_spec(
        spec_id=spec_id,
        artifacts=(
            ArtifactSpec(role="weights", filename=ckpt_path.name, size_bytes=len(ckpt_bytes), sha256=_sha256_bytes(ckpt_bytes), provider="direct_url"),
            ArtifactSpec(role="config", filename=cfg_path.name, size_bytes=len(cfg_bytes), sha256=_sha256_bytes(cfg_bytes), provider="direct_url"),
        ),
    )
    dest_dir = legacy_root / spec_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    _ = (dest_dir / ckpt_path.name).write_bytes(ckpt_bytes)
    _ = (dest_dir / cfg_path.name).write_bytes(cfg_bytes)

    # 1. CPU rejects 'fp16' and 'bf16' via worker_process._handle_load with UNSUPPORTED_PRECISION
    for bad_prec in ("fp16", "bf16"):
        req_env: dict[str, object] = {
            "protocol_version": PROTOCOL_VERSION,
            "req_id": f"req-{bad_prec}",
            "generation_id": 1,
            "command": "load",
            "job_id": "job-prec",
            "payload": LoadCommandPayload(
                model_spec=spec,
                device_policy=DevicePolicy(requested_device=InferenceDevice.CPU),
                artifact_policy=ArtifactPolicy(offline_mode=True),
                load_options={"precision": bad_prec},
            ).to_dict(),
        }
        fake_stdout = io.StringIO()
        fake_stderr = io.StringIO()
        session = SessionState(
            generation_id=1,
            artifact_store=ArtifactStore(tmp_path / f"store_{bad_prec}", legacy_cache_dirs=(legacy_root,)),
        )
        pstream = ProgressStream(fake_stderr, fake_stdout, generation_id=1)
        _handle_load(req_env, fake_stdout, session, pstream)
        replies = [json.loads(ln) for ln in fake_stdout.getvalue().splitlines() if ln.strip()]
        reply_msgs = [m for m in replies if "status" in m]
        assert len(reply_msgs) == 1
        assert reply_msgs[0]["status"] == "error"
        assert reply_msgs[0]["error"]["code"] == "UNSUPPORTED_PRECISION"
        assert session.adapter is None

    # 2. CUDA rejects unsupported bf16 (pymss CUDA autocast only supports fp16/fp32) and enforces fp32 vs fp16
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    resolved = ResolvedArtifacts(files_by_role={"weights": (ckpt_path,), "config": (cfg_path,)}, primary_weights=ckpt_path, config_file=cfg_path)
    opts = RoFormerOptions(chunk_preset="big", roformer_overlap=2)
    adapter = PyMSSAdapter()
    with pytest.raises(AdapterError) as exc_bf16:
        adapter.load(spec, resolved, "cuda:0", 0.0, opts, lambda _s, _p, _t: None, precision="bf16")
    assert exc_bf16.value.code == "UNSUPPORTED_PRECISION"
    assert adapter.state == AdapterState.UNLOADED


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_phase3_real_cuda_precision_enforcement_fp32_fp16(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pymss validates the CUDA device ID against the real device count, so this part needs a GPU."""
    assets_dir = tmp_path / "assets_prec_cuda"
    assets_dir.mkdir()
    ckpt_path, cfg_path, _ = _build_roformer_test_assets(assets_dir)
    ckpt_bytes = ckpt_path.read_bytes()
    cfg_bytes = cfg_path.read_bytes()
    spec = _make_roformer_spec(
        spec_id="bs_roformer.prec_test",
        artifacts=(
            ArtifactSpec(role="weights", filename=ckpt_path.name, size_bytes=len(ckpt_bytes), sha256=_sha256_bytes(ckpt_bytes), provider="direct_url"),
            ArtifactSpec(role="config", filename=cfg_path.name, size_bytes=len(cfg_bytes), sha256=_sha256_bytes(cfg_bytes), provider="direct_url"),
        ),
    )
    resolved = ResolvedArtifacts(files_by_role={"weights": (ckpt_path,), "config": (cfg_path,)}, primary_weights=ckpt_path, config_file=cfg_path)
    opts = RoFormerOptions(chunk_preset="big", roformer_overlap=2)

    orig_module_to = torch.nn.Module.to
    monkeypatch.setattr(
        torch.nn.Module,
        "to",
        lambda self, dev, *a, **kw: orig_module_to(self, torch.device("cpu"), *a, **kw)
        if str(dev).startswith("cuda")
        else orig_module_to(self, dev, *a, **kw),
    )

    adapter_fp32 = PyMSSAdapter()
    adapter_fp32.load(spec, resolved, "cuda:0", 0.0, opts, lambda _s, _p, _t: None, precision="fp32")
    assert adapter_fp32.resolved_precision == "fp32"
    _, prec_fp32 = adapter_fp32.resolve_runtime_options(opts)
    assert prec_fp32 == "fp32"
    assert adapter_fp32._use_amp is False  # pyright: ignore[reportPrivateUsage]
    adapter_fp32.unload()

    adapter_fp16 = PyMSSAdapter()
    adapter_fp16.load(spec, resolved, "cuda:0", 0.0, opts, lambda _s, _p, _t: None, precision="fp16")
    assert adapter_fp16.resolved_precision == "fp16"
    _, prec_fp16 = adapter_fp16.resolve_runtime_options(opts)
    assert prec_fp16 == "fp16"
    assert adapter_fp16._use_amp is True  # pyright: ignore[reportPrivateUsage]
    adapter_fp16.unload()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_phase3_real_cuda_precision_execution(tmp_path: Path) -> None:
    """Exercises real CUDA GPU inference via PyMSSAdapter verifying active autocast state for fp32/fp16 and bf16 rejection."""
    assets_dir = tmp_path / "assets_cuda_real"
    assets_dir.mkdir()
    ckpt_path, cfg_path, _ = _build_roformer_test_assets(assets_dir)
    spec = _make_roformer_spec(
        artifacts=(
            ArtifactSpec(role="weights", filename=ckpt_path.name, size_bytes=ckpt_path.stat().st_size, sha256=_sha256_bytes(ckpt_path.read_bytes()), provider="direct_url"),
            ArtifactSpec(role="config", filename=cfg_path.name, size_bytes=cfg_path.stat().st_size, sha256=_sha256_bytes(cfg_path.read_bytes()), provider="direct_url"),
        )
    )
    resolved = ResolvedArtifacts(
        files_by_role={"weights": (ckpt_path,), "config": (cfg_path,)},
        primary_weights=ckpt_path,
        config_file=cfg_path,
    )
    opts = RoFormerOptions(chunk_preset="big", roformer_overlap=2)
    audio = np.full((320, 2), 0.15, dtype=np.float32)

    adapter_bf16 = PyMSSAdapter()
    with pytest.raises(AdapterError) as exc_bf16:
        adapter_bf16.load(spec, resolved, "cuda:0", 0.0, opts, lambda _s, _p, _t: None, precision="bf16")
    assert exc_bf16.value.code == "UNSUPPORTED_PRECISION"

    for req_prec in ("fp32", "fp16"):
        adapter = PyMSSAdapter()
        try:
            adapter.load(spec, resolved, "cuda:0", 0.0, opts, lambda _s, _p, _t: None, precision=req_prec)
            assert adapter.resolved_device == "cuda:0"
            assert adapter.resolved_precision == req_prec

            seen_states: list[tuple[bool, torch.dtype]] = []
            sep_obj = adapter._sep  # pyright: ignore[reportPrivateUsage]
            assert sep_obj is not None and getattr(sep_obj, "model", None) is not None
            model_obj = sep_obj.model
            handle = model_obj.register_forward_pre_hook(
                lambda _m, _inp, states=seen_states: states.append(
                    (bool(torch.is_autocast_enabled("cuda")), torch.get_autocast_dtype("cuda"))
                )
            )
            try:
                out = adapter.separate(audio, 44100, opts, lambda _s, _p, _t: None)
            finally:
                handle.remove()

            assert out.stems["vocals"].shape == (320, 2)
            assert np.all(np.isfinite(out.stems["vocals"]))
            assert seen_states
            if req_prec == "fp32":
                assert all(enabled is False for enabled, _dtype in seen_states)
            else:
                assert all(enabled is True and dtype == torch.float16 for enabled, dtype in seen_states)
        finally:
            adapter.unload()

