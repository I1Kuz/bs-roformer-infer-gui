from __future__ import annotations

import copy
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from app.core.validation import ContractValidationError
from app.inference.adapters import ResolvedArtifacts
from app.inference.contracts import (
    PROTOCOL_VERSION,
    ArtifactPolicy,
    ClippingPolicy,
    ConflictPolicy,
    DevicePolicy,
    ErrorDetail,
    ExportedFileInfo,
    ExportPolicy,
    InferDoneEventPayload,
    InferStartEventPayload,
    InputFingerprint,
    JobRequestSnapshot,
    JobResult,
    LoadCommandPayload,
    LoadResponseData,
    ModelLoadedEventPayload,
    ModelLoadingEventPayload,
    OutputPolicy,
    ProgressEventPayload,
    PublishManifest,
    ReadyEventPayload,
    SampleRateMode,
    SessionKey,
    StageEventPayload,
    compute_result_compat_digest,
    validate_ipc_envelope,
)
from app.inference.options import (
    DemucsOptions,
    RoFormerOptions,
    build_typed_options,
    get_supported_option_keys,
    validate_model_options,
)
from app.inference.protocol import AudioExportFormat, InferenceDevice
from app.models.contracts import (
    ARCHITECTURE_SUPPORTED_PARAMETERS,
    ModelSpec,
    ParameterFieldSpec,
    sanitize_track_stem,
    sha256_canonical_json,
)

_SAMPLE_SHA = "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd"
_SAMPLE_SHA_2 = "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e"


def _make_bs_roformer_dict() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "id": "bs_roformer.viperx_vocals",
        "revision": "1.0.0",
        "name": "BS-RoFormer Vocals",
        "architecture": "bs_roformer",
        "backend_id": "bs_roformer_infer",
        "source": "builtin",
        "integrity_level": "sha256",
        "stems": ["vocals"],
        "derived_outputs": [
            {
                "name": "instrumental",
                "operation": "mixture_minus",
                "sources": ["vocals"],
                "default_enabled": True,
            }
        ],
        "audio_contract": {
            "native_sample_rate": 44100,
            "canonical_channels": 2,
            "supported_channels": ["mono", "stereo"],
            "stereo_to_mono_policy": "average",
            "length_tolerance_samples": 512,
        },
        "device_support": {
            "supports_cuda": True,
            "supports_cpu": True,
            "measured_min_vram_gb": None,
        },
        "parameter_schema": {
            "chunk_preset": {
                "type": "enum",
                "unit": "preset",
                "default": "auto",
                "min": None,
                "max": None,
                "enum": ["auto", "small", "medium", "big", "huge"],
                "requires_reload": False,
            },
            "roformer_overlap": {
                "type": "int",
                "unit": "steps",
                "default": 4,
                "min": 1,
                "max": 16,
                "enum": None,
                "requires_reload": False,
            },
        },
        "presets": [
            {
                "id": "balanced",
                "label": "Balanced",
                "options": {"chunk_preset": "auto", "roformer_overlap": 4},
            }
        ],
        "measured_benchmarks": [],
        "artifacts": [
            {
                "role": "weights",
                "filename": "BS-Rofo-SW-Fixed.ckpt",
                "size_bytes": 699412152,
                "sha256": _SAMPLE_SHA_2,
                "provider": "direct_url",
                "urls": ["https://example.invalid/BS-Rofo-SW-Fixed.ckpt"],
                "required": True,
            }
        ],
        "legacy_ids": ["roformer-model-bs-roformer-sw-by-jarredou"],
    }


def _make_htdemucs_6s_dict() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "id": "demucs.htdemucs_6s",
        "revision": "1.0.0",
        "name": "HTDemucs 6S",
        "architecture": "htdemucs_6s",
        "backend_id": "demucs_infer",
        "source": "builtin",
        "integrity_level": "sha256",
        "stems": ["drums", "bass", "other", "vocals", "guitar", "piano"],
        "derived_outputs": [],
        "audio_contract": {
            "native_sample_rate": 44100,
            "canonical_channels": 2,
            "supported_channels": ["mono", "stereo"],
            "stereo_to_mono_policy": "average",
            "length_tolerance_samples": 0,
        },
        "device_support": {
            "supports_cuda": True,
            "supports_cpu": True,
            "measured_min_vram_gb": None,
        },
        "parameter_schema": {
            "segment_sec": {
                "type": "float",
                "unit": "seconds",
                "default": 7.8,
                "min": 2.0,
                "max": 7.8,
                "enum": None,
                "requires_reload": False,
            },
            "demucs_overlap": {
                "type": "float",
                "unit": "ratio",
                "default": 0.25,
                "min": 0.05,
                "max": 0.75,
                "enum": None,
                "requires_reload": False,
            },
            "shifts": {
                "type": "int",
                "unit": "count",
                "default": 1,
                "min": 0,
                "max": 10,
                "enum": None,
                "requires_reload": False,
            },
        },
        "presets": [
            {
                "id": "fast",
                "label": "Fast",
                "options": {"segment_sec": 7.8, "demucs_overlap": 0.1, "shifts": 0},
            }
        ],
        "measured_benchmarks": [],
        "artifacts": [
            {
                "role": "weights",
                "filename": "5c90dfd2-34c22ccb.th",
                "size_bytes": 54996327,
                "sha256": _SAMPLE_SHA,
                "provider": "direct_url",
                "urls": ["https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th"],
                "required": True,
            }
        ],
        "legacy_ids": [],
    }


def _make_local_model_dict() -> dict[str, Any]:
    d = _make_bs_roformer_dict()
    d["id"] = "local.my-custom-vocals"
    d["revision"] = "local-abcdef012345"
    d["source"] = "local"
    d["artifacts"][0]["provider"] = "local_copy"
    d["artifacts"][0]["urls"] = []
    return d


# ---------------------------------------------------------------------------
# Positive tests
# ---------------------------------------------------------------------------


def test_modelspec_valid_architectures_and_roundtrip() -> None:
    for raw in (_make_bs_roformer_dict(), _make_htdemucs_6s_dict(), _make_local_model_dict()):
        spec = ModelSpec.from_dict(raw)
        roundtrip = ModelSpec.from_dict(spec.to_dict())
        assert roundtrip == spec
        assert spec.spec_digest() == roundtrip.spec_digest()

    demucs_spec = ModelSpec.from_dict(_make_htdemucs_6s_dict())
    typed = build_typed_options(demucs_spec, {"segment_sec": 6.5, "demucs_overlap": 0.25, "shifts": 2})
    assert isinstance(typed, DemucsOptions)
    assert typed.segment_sec == 6.5
    assert typed.shifts == 2

    roformer_spec = ModelSpec.from_dict(_make_bs_roformer_dict())
    typed_r = build_typed_options(roformer_spec, {"chunk_preset": "big"})
    assert isinstance(typed_r, RoFormerOptions)
    assert typed_r.chunk_preset == "big"
    assert typed_r.roformer_overlap == 4


def test_job_snapshot_creation_roundtrip_and_deep_immutability(tmp_path: Path) -> None:
    spec = ModelSpec.from_dict(_make_bs_roformer_dict())
    snap = JobRequestSnapshot.create(
        job_id="7f3c9c80-4e1e-4d5a-9b2a-1d2c3e4f5a6b",
        created_at="2026-12-07T18:30:00Z",
        input_file=str(tmp_path / "track.wav"),
        input_fingerprint=InputFingerprint(size_bytes=123456, sha256=_SAMPLE_SHA),
        model_spec=spec,
        raw_options={"chunk_preset": "small", "roformer_overlap": 6},
        derived_outputs_enabled=("instrumental",),
        device_policy=DevicePolicy(requested_device=InferenceDevice.CUDA, vram_limit_gb=6.0),
        artifact_policy=ArtifactPolicy(offline_mode=True),
        export_policy=ExportPolicy(
            format=AudioExportFormat.FLAC,
            sample_rate_mode=SampleRateMode.SOURCE,
            conflict_policy=ConflictPolicy.SKIP_IF_COMPATIBLE,
            clipping_policy=ClippingPolicy.LINEAR_ATTENUATE,
        ),
        base_output_dir=str(tmp_path / "out"),
    )

    assert snap.output_policy.target_dir == str(tmp_path / "out" / "track__7f3c9c80-4e1e-4d5a-9b2a-1d2c3e4f5a6b")

    # Roundtrip preserves all digests and validations
    restored = JobRequestSnapshot.from_dict(snap.to_dict())
    assert restored == snap

    # Nested dict and schema mappings must be deeply immutable
    with pytest.raises(TypeError):
        snap.model_options["roformer_overlap"] = 8  # type: ignore[index]
    with pytest.raises(TypeError):
        snap.model_spec_snapshot.parameter_schema["roformer_overlap"] = None  # type: ignore[index]
    with pytest.raises(TypeError):
        snap.model_spec_snapshot.presets[0].options["roformer_overlap"] = 9  # type: ignore[index]


def test_result_compat_digest_sensitivity_and_job_result_modes() -> None:
    fp = InputFingerprint(size_bytes=1024, sha256=_SAMPLE_SHA)
    d1 = compute_result_compat_digest(
        input_fingerprint=fp,
        model_id="demucs.htdemucs_6s",
        revision="1.0.0",
        spec_digest=_SAMPLE_SHA_2,
        resolved_options={"segment_sec": 7.8, "demucs_overlap": 0.25, "shifts": 1},
        resolved_device="cuda:0",
        precision="fp32",
        seed=42,
        derived_outputs_enabled=(),
        export_policy=ExportPolicy(format=AudioExportFormat.WAV_32_FLOAT),
        backend_runtime_version="demucs-infer==4.4.0",
    )
    d_mp3 = compute_result_compat_digest(
        input_fingerprint=fp,
        model_id="demucs.htdemucs_6s",
        revision="1.0.0",
        spec_digest=_SAMPLE_SHA_2,
        resolved_options={"segment_sec": 7.8, "demucs_overlap": 0.25, "shifts": 1},
        resolved_device="cuda:0",
        precision="fp32",
        seed=42,
        derived_outputs_enabled=(),
        export_policy=ExportPolicy(format=AudioExportFormat.MP3_320),
        backend_runtime_version="demucs-infer==4.4.0",
    )
    d_cpu = compute_result_compat_digest(
        input_fingerprint=fp,
        model_id="demucs.htdemucs_6s",
        revision="1.0.0",
        spec_digest=_SAMPLE_SHA_2,
        resolved_options={"segment_sec": 7.8, "demucs_overlap": 0.25, "shifts": 1},
        resolved_device="cpu",
        precision="fp32",
        seed=42,
        derived_outputs_enabled=(),
        export_policy=ExportPolicy(format=AudioExportFormat.WAV_32_FLOAT),
        backend_runtime_version="demucs-infer==4.4.0",
    )
    assert d1 != d_mp3
    assert d1 != d_cpu

    # Skipped JobResult requires empty created_files and supports existing_files
    file_info = ExportedFileInfo(
        stem="vocals",
        kind="stem",
        path="D:/Out/track__prev/track_vocals.wav",
        format=AudioExportFormat.WAV_32_FLOAT.value,
        sample_rate=44100,
        channels=2,
        duration_samples=44100,
        peak=0.8,
        size_bytes=352844,
    )
    res_skipped = JobResult(
        job_id="job-new",
        status="Finished",
        output_dir="D:/Out/track__prev",
        manifest_path="D:/Out/track__prev/manifest.json",
        resolved_device="cuda:0",
        resolved_options={"segment_sec": 7.8},
        source_sample_rate=44100,
        processing_sample_rate=44100,
        export_sample_rate=44100,
        attenuation_factor=1.0,
        skipped_existing=True,
        reused_from_job_id="job-prev",
        created_files=(),
        existing_files=(file_info,),
    )
    assert JobResult.from_dict(res_skipped.to_dict()) == res_skipped


# ---------------------------------------------------------------------------
# Negative tests
# ---------------------------------------------------------------------------


def test_reject_unknown_parameter_and_out_of_range_and_bool_int() -> None:
    spec = ModelSpec.from_dict(_make_htdemucs_6s_dict())

    with pytest.raises(ContractValidationError) as err_unk:
        _ = validate_model_options(spec, {"unknown_param": 123})
    assert err_unk.value.code == "UNKNOWN_PARAMETER"

    # Demucs segment_sec max is 7.8 per Phase 0
    with pytest.raises(ContractValidationError) as err_max:
        _ = validate_model_options(spec, {"segment_sec": 8.0})
    assert err_max.value.code == "INVALID_PARAMETER_VALUE"

    # bool must NOT be accepted as int
    with pytest.raises(ContractValidationError) as err_bool:
        _ = validate_model_options(spec, {"shifts": True})
    assert err_bool.value.code == "INVALID_PARAMETER_VALUE"

    roformer_spec = ModelSpec.from_dict(_make_bs_roformer_dict())
    with pytest.raises(ContractValidationError) as err_enum:
        _ = validate_model_options(roformer_spec, {"chunk_preset": "invalid_preset"})
    assert err_enum.value.code == "INVALID_PARAMETER_VALUE"


def test_reject_incompatible_schema_version_and_unknown_fields() -> None:
    raw = _make_bs_roformer_dict()
    raw["schema_version"] = 99
    with pytest.raises(ContractValidationError) as err:
        _ = ModelSpec.from_dict(raw)
    assert err.value.code == "UNSUPPORTED_SCHEMA_VERSION"

    raw2 = _make_bs_roformer_dict()
    raw2["unexpected_extra"] = "bad"
    with pytest.raises(ContractValidationError) as err2:
        _ = ModelSpec.from_dict(raw2)
    assert err2.value.code == "UNKNOWN_FIELD"


def test_reject_derived_stem_collision_and_unknown_source() -> None:
    raw = _make_bs_roformer_dict()
    raw["stems"] = ["instrumental"]
    raw["derived_outputs"][0]["name"] = "instrumental"
    raw["derived_outputs"][0]["sources"] = ["instrumental"]
    with pytest.raises(ContractValidationError) as err:
        _ = ModelSpec.from_dict(raw)
    assert err.value.code == "DERIVED_NAME_COLLISION"

    raw2 = _make_bs_roformer_dict()
    raw2["derived_outputs"][0]["sources"] = ["nonexistent_stem"]
    with pytest.raises(ContractValidationError) as err2:
        _ = ModelSpec.from_dict(raw2)
    assert err2.value.code == "INVALID_DERIVED_SOURCE"


@pytest.mark.parametrize("bad_name", ["../evil.ckpt", "dir/file.ckpt", "a\\b.ckpt", "CON", "NUL.txt", "a:b"])
def test_reject_path_traversal_and_reserved_names(bad_name: str) -> None:
    raw = _make_bs_roformer_dict()
    raw["artifacts"][0]["filename"] = bad_name
    with pytest.raises(ContractValidationError):
        _ = ModelSpec.from_dict(raw)


@pytest.mark.parametrize("bad_stem", ["../vocals", "a/b", "CON", "aux", "prn", ""])
def test_reject_unsafe_stem_names(bad_stem: str) -> None:
    raw = _make_bs_roformer_dict()
    raw["stems"] = [bad_stem]
    raw["derived_outputs"] = []
    with pytest.raises(ContractValidationError):
        _ = ModelSpec.from_dict(raw)


def test_sanitize_track_stem_handles_reserved_and_long_names() -> None:
    assert sanitize_track_stem("CON") == "track_CON"
    assert sanitize_track_stem("CON.wav") == "track_CON.wav"
    assert sanitize_track_stem("..//track:name*?") == "__track_name__"
    long_stem = "a" * 120
    assert len(sanitize_track_stem(long_stem)) == 64


def test_reject_nan_inf_and_model_id_dotdot_and_duplicate_presets() -> None:
    spec = ModelSpec.from_dict(_make_htdemucs_6s_dict())
    for bad_float in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ContractValidationError):
            _ = validate_model_options(spec, {"segment_sec": bad_float})
        with pytest.raises(ContractValidationError):
            _ = DevicePolicy(requested_device=InferenceDevice.CUDA, vram_limit_gb=bad_float)

    raw_dotdot = _make_bs_roformer_dict()
    raw_dotdot["id"] = "bs..roformer"
    with pytest.raises(ContractValidationError) as err_id:
        _ = ModelSpec.from_dict(raw_dotdot)
    assert err_id.value.code == "INVALID_IDENTIFIER"

    raw_dup_preset = _make_bs_roformer_dict()
    raw_dup_preset["presets"].append(copy.deepcopy(raw_dup_preset["presets"][0]))
    with pytest.raises(ContractValidationError) as err_dup:
        _ = ModelSpec.from_dict(raw_dup_preset)
    assert err_dup.value.code == "DUPLICATE_PRESET"


def test_nullable_seed_and_strict_schema_requirements() -> None:
    raw = _make_htdemucs_6s_dict()
    raw["parameter_schema"]["seed"] = {
        "type": "int",
        "unit": "seed",
        "default": None,
        "min": 0,
        "max": 2147483647,
        "enum": None,
        "requires_reload": False,
        "nullable": True,
    }
    spec = ModelSpec.from_dict(raw)
    opts_none = build_typed_options(spec, {})
    assert isinstance(opts_none, DemucsOptions)
    assert opts_none.seed is None

    opts_seeded = build_typed_options(spec, {"seed": 42})
    assert isinstance(opts_seeded, DemucsOptions)
    assert opts_seeded.seed == 42

    # Missing required schema key must raise rather than silently falling back
    raw_broken = _make_bs_roformer_dict()
    del raw_broken["parameter_schema"]["roformer_overlap"]
    raw_broken["presets"] = []
    broken_spec = ModelSpec.from_dict(raw_broken)
    with pytest.raises(ContractValidationError) as err_missing:
        _ = build_typed_options(broken_spec, {})
    assert err_missing.value.code == "MISSING_SCHEMA_PARAMETER"


def test_output_policy_snapshot_digest_tamper_and_job_result_invariants(tmp_path: Path) -> None:
    base = tmp_path / "out"
    # Nested target_dir (2 levels) or escaped path must fail
    with pytest.raises(ContractValidationError):
        _ = OutputPolicy(base_dir=str(base), safe_track_stem="song", target_dir=str(base / "a" / "b"))
    with pytest.raises(ContractValidationError):
        _ = OutputPolicy(base_dir=str(base), safe_track_stem="song", target_dir=str(tmp_path / "outside"))

    spec = ModelSpec.from_dict(_make_bs_roformer_dict())
    snap = JobRequestSnapshot.create(
        job_id="7f3c9c80-4e1e-4d5a-9b2a-1d2c3e4f5a6b",
        created_at="2026-12-07T18:30:00Z",
        input_file=str(tmp_path / "track.wav"),
        input_fingerprint=InputFingerprint(size_bytes=100, sha256=_SAMPLE_SHA),
        model_spec=spec,
        raw_options={},
        derived_outputs_enabled=(),
        device_policy=DevicePolicy(requested_device=InferenceDevice.AUTO),
        artifact_policy=ArtifactPolicy(),
        export_policy=ExportPolicy(),
        base_output_dir=str(base),
    )

    tampered = snap.to_dict()
    tampered["request_digest"] = _SAMPLE_SHA_2
    with pytest.raises(ContractValidationError) as err_digest:
        _ = JobRequestSnapshot.from_dict(tampered)
    assert err_digest.value.code == "DIGEST_MISMATCH"

    tampered_dir = snap.to_dict()
    tampered_dir["output_policy"]["target_dir"] = str(base / "wrong_dir_name")
    with pytest.raises(ContractValidationError):
        _ = JobRequestSnapshot.from_dict(tampered_dir)

    # Non-skipped JobResult cannot have empty created_files
    with pytest.raises(ContractValidationError):
        _ = JobResult(
            job_id="job-1",
            status="Finished",
            output_dir=str(base / "x"),
            manifest_path=str(base / "x" / "manifest.json"),
            resolved_device="cpu",
            resolved_options={},
            source_sample_rate=44100,
            processing_sample_rate=44100,
            export_sample_rate=44100,
            attenuation_factor=1.0,
            skipped_existing=False,
            reused_from_job_id=None,
            created_files=(),
            existing_files=(),
        )

    # Error IPC envelope requires valid ErrorDetail
    err_env = {
        "protocol_version": PROTOCOL_VERSION,
        "req_id": "req-1",
        "generation_id": 1,
        "job_id": "job-1",
        "response_for": "infer",
        "status": "error",
        "error": ErrorDetail(code="CUDA_OOM", message="Out of memory", recoverable=True).to_dict(),
    }
    assert validate_ipc_envelope(err_env)["status"] == "error"

    bad_err_env = copy.deepcopy(err_env)
    bad_err_env["error"] = "plain string"
    with pytest.raises(ContractValidationError):
        _ = validate_ipc_envelope(bad_err_env)


def test_reject_unsupported_backend_architecture_and_missing_sha256() -> None:
    raw = _make_htdemucs_6s_dict()
    raw["backend_id"] = "bs_roformer_infer"  # does not support htdemucs_6s
    with pytest.raises(ContractValidationError) as err:
        _ = ModelSpec.from_dict(raw)
    assert err.value.code == "UNSUPPORTED_BACKEND_ARCHITECTURE"

    raw2 = _make_htdemucs_6s_dict()
    raw2["artifacts"][0]["sha256"] = None
    with pytest.raises(ContractValidationError) as err2:
        _ = ModelSpec.from_dict(raw2)
    assert err2.value.code == "MISSING_ARTIFACT_HASH"


def test_ipc_envelope_and_session_key_and_manifest_validation(tmp_path: Path) -> None:
    ready = {
        "protocol_version": PROTOCOL_VERSION,
        "event": "ready",
        "generation_id": 1,
        "req_id": None,
        "job_id": None,
        "payload": ReadyEventPayload(
            available_backends=("bs_roformer_infer", "demucs_infer"),
            unavailable_backends={},
        ).to_dict(),
    }
    assert validate_ipc_envelope(ready)["event"] == "ready"

    bad_proto = copy.deepcopy(ready)
    bad_proto["protocol_version"] = 2
    with pytest.raises(ContractValidationError) as err_proto:
        _ = validate_ipc_envelope(bad_proto)
    assert err_proto.value.code == "UNSUPPORTED_PROTOCOL_VERSION"

    spec = ModelSpec.from_dict(_make_htdemucs_6s_dict())
    k1 = SessionKey.build(
        spec=spec,
        spec_digest=spec.spec_digest(),
        resolved_device="cuda:0",
        vram_limit_gb=6.0,
        load_options={"precision": "fp32"},
    )
    k2 = SessionKey.build(
        spec=spec,
        spec_digest=spec.spec_digest(),
        resolved_device="cpu",
        vram_limit_gb=6.0,
        load_options={"precision": "fp32"},
    )
    assert k1 != k2

    manifest = PublishManifest(
        schema_version=1,
        job_id="7f3c9c80-4e1e-4d5a-9b2a-1d2c3e4f5a6b",
        committed_at="2026-12-07T18:35:00Z",
        request_digest=_SAMPLE_SHA,
        result_compat_digest=_SAMPLE_SHA_2,
        spec_digest=spec.spec_digest(),
        model_id=spec.id,
        revision=spec.revision,
        resolved_device="cuda:0",
        resolved_options={"segment_sec": 7.8},
        input_fingerprint=InputFingerprint(size_bytes=5000, sha256=_SAMPLE_SHA),
        source_sample_rate=48000,
        processing_sample_rate=44100,
        export_sample_rate=44100,
        attenuation_factor=1.0,
        created_files=(
            ExportedFileInfo(
                stem="vocals",
                kind="stem",
                path=str(tmp_path / "vocals.wav"),
                format="WAV 32-bit (Float)",
                sample_rate=44100,
                channels=2,
                duration_samples=44100,
                peak=0.75,
                size_bytes=352844,
            ),
        ),
    )
    assert PublishManifest.from_dict(manifest.to_dict()) == manifest

    # allow_nan=False prevents NaN in canonical JSON digests
    with pytest.raises(ValueError):
        _ = sha256_canonical_json({"x": float("nan")})

    # Duplicate artifact filename and missing weights artifact must fail
    raw_dup_art = _make_bs_roformer_dict()
    raw_dup_art["artifacts"].append(copy.deepcopy(raw_dup_art["artifacts"][0]))
    with pytest.raises(ContractValidationError) as err_dup_art:
        _ = ModelSpec.from_dict(raw_dup_art)
    assert err_dup_art.value.code == "DUPLICATE_ARTIFACT"

    raw_no_weights = _make_bs_roformer_dict()
    raw_no_weights["artifacts"][0]["role"] = "config"
    with pytest.raises(ContractValidationError) as err_no_w:
        _ = ModelSpec.from_dict(raw_no_weights)
    assert err_no_w.value.code == "MISSING_WEIGHTS_ARTIFACT"

    # AudioContract contradiction: canonical_channels=1 + stereo_to_mono_policy='reject' + 'stereo' in supported_channels
    raw_bad_audio = _make_bs_roformer_dict()
    raw_bad_audio["audio_contract"]["canonical_channels"] = 1
    raw_bad_audio["audio_contract"]["stereo_to_mono_policy"] = "reject"
    with pytest.raises(ContractValidationError):
        _ = ModelSpec.from_dict(raw_bad_audio)

    # ReadyEventPayload cannot mark a backend both available and unavailable
    with pytest.raises(ContractValidationError):
        _ = ReadyEventPayload(
            available_backends=("demucs_infer",),
            unavailable_backends={"demucs_infer": "missing"},
        )

    # Success response cannot carry non-null error
    with pytest.raises(ContractValidationError) as err_succ:
        _ = validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-1",
                "generation_id": 1,
                "job_id": "job-1",
                "response_for": "infer",
                "status": "success",
                "data": {},
                "error": {"code": "X", "message": "err", "recoverable": True},
            }
        )
    assert err_succ.value.code == "INVALID_ENVELOPE"

    # Duplicate derived_outputs_enabled in JobRequestSnapshot must fail
    with pytest.raises(ContractValidationError) as err_dup_der:
        _ = JobRequestSnapshot.create(
            job_id="7f3c9c80-4e1e-4d5a-9b2a-1d2c3e4f5a6b",
            created_at="2026-12-07T18:30:00Z",
            input_file=str(tmp_path / "track.wav"),
            input_fingerprint=InputFingerprint(size_bytes=100, sha256=_SAMPLE_SHA),
            model_spec=ModelSpec.from_dict(_make_bs_roformer_dict()),
            raw_options={},
            derived_outputs_enabled=("instrumental", "instrumental"),
            device_policy=DevicePolicy(requested_device=InferenceDevice.AUTO),
            artifact_policy=ArtifactPolicy(),
            export_policy=ExportPolicy(),
            base_output_dir=str(tmp_path / "out"),
        )
    assert err_dup_der.value.code == "INVALID_DERIVED_OUTPUT"


def test_p1_mapping_proxy_backing_dict_isolation(tmp_path: Path) -> None:
    base_spec = ModelSpec.from_dict(_make_bs_roformer_dict())
    backing_schema: dict[str, ParameterFieldSpec] = dict(base_spec.parameter_schema)
    proxy_schema = MappingProxyType(backing_schema)

    spec = ModelSpec(
        schema_version=base_spec.schema_version,
        id=base_spec.id,
        revision=base_spec.revision,
        name=base_spec.name,
        architecture=base_spec.architecture,
        backend_id=base_spec.backend_id,
        source=base_spec.source,
        integrity_level=base_spec.integrity_level,
        stems=base_spec.stems,
        derived_outputs=base_spec.derived_outputs,
        audio_contract=base_spec.audio_contract,
        device_support=base_spec.device_support,
        parameter_schema=proxy_schema,
        presets=base_spec.presets,
        measured_benchmarks=base_spec.measured_benchmarks,
        artifacts=base_spec.artifacts,
        legacy_ids=base_spec.legacy_ids,
    )
    digest_before = spec.spec_digest()
    backing_schema["roformer_overlap"] = ParameterFieldSpec(type="int", unit="steps", default=8, min=1, max=16)
    assert spec.parameter_schema["roformer_overlap"].default == 4
    assert spec.spec_digest() == digest_before

    backing_unavail: dict[str, str] = {"pymss_core": "not installed"}
    ready = ReadyEventPayload(
        available_backends=("bs_roformer_infer",),
        unavailable_backends=MappingProxyType(backing_unavail),
    )
    backing_unavail["demucs_infer"] = "mutated"
    assert dict(ready.unavailable_backends) == {"pymss_core": "not installed"}

    w_path = tmp_path / "model.ckpt"
    backing_files: dict[str, tuple[Path, ...]] = {"weights": (w_path,)}
    resolved = ResolvedArtifacts(files_by_role=MappingProxyType(backing_files), primary_weights=w_path)
    backing_files["config"] = (tmp_path / "cfg.yaml",)
    assert set(resolved.files_by_role.keys()) == {"weights"}


def test_p1_reject_unmapped_schema_parameter_and_sync_option_tables() -> None:
    for arch, supported in ARCHITECTURE_SUPPORTED_PARAMETERS.items():
        assert get_supported_option_keys(arch) == supported

    raw = _make_bs_roformer_dict()
    raw["parameter_schema"]["batch_size"] = {
        "type": "int",
        "unit": "count",
        "default": 1,
        "min": 1,
        "max": 16,
        "enum": None,
        "requires_reload": False,
    }
    with pytest.raises(ContractValidationError) as err_spec:
        _ = ModelSpec.from_dict(raw)
    assert err_spec.value.code == "UNSUPPORTED_SCHEMA_PARAMETER"


def test_p1_ipc_command_and_event_payload_validation(tmp_path: Path) -> None:
    # infer without job_id -> rejected
    with pytest.raises(ContractValidationError):
        _ = validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-1",
                "generation_id": 1,
                "command": "infer",
                "job_id": None,
            }
        )

    # infer with job_id but missing snapshot -> rejected
    with pytest.raises(ContractValidationError) as err_no_snap:
        _ = validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-1",
                "generation_id": 1,
                "command": "infer",
                "job_id": "job-1",
            }
        )
    assert err_no_snap.value.code == "MISSING_FIELD"

    # infer with valid snapshot -> accepted; mismatched job_id -> rejected
    spec = ModelSpec.from_dict(_make_bs_roformer_dict())
    snap = JobRequestSnapshot.create(
        job_id="7f3c9c80-4e1e-4d5a-9b2a-1d2c3e4f5a6b",
        created_at="2026-12-07T18:30:00Z",
        input_file=str(tmp_path / "track.wav"),
        input_fingerprint=InputFingerprint(size_bytes=100, sha256=_SAMPLE_SHA),
        model_spec=spec,
        raw_options={},
        derived_outputs_enabled=(),
        device_policy=DevicePolicy(requested_device=InferenceDevice.AUTO),
        artifact_policy=ArtifactPolicy(),
        export_policy=ExportPolicy(),
        base_output_dir=str(tmp_path / "out"),
    )
    assert (
        validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-2",
                "generation_id": 1,
                "command": "infer",
                "job_id": snap.job_id,
                "snapshot": snap.to_dict(),
            }
        )["command"]
        == "infer"
    )
    with pytest.raises(ContractValidationError):
        _ = validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-2",
                "generation_id": 1,
                "command": "infer",
                "job_id": "other-job-id",
                "snapshot": snap.to_dict(),
            }
        )

    # unknown command -> rejected
    with pytest.raises(ContractValidationError) as err_cmd:
        _ = validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-3",
                "generation_id": 1,
                "command": "do_magic",
            }
        )
    assert err_cmd.value.code == "UNKNOWN_IPC_COMMAND"

    # broken progress payload -> rejected
    with pytest.raises(ContractValidationError):
        _ = validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-4",
                "generation_id": 1,
                "job_id": "job-1",
                "event": "progress",
                "payload": {"progress": "broken"},
            }
        )
    with pytest.raises(ContractValidationError):
        _ = validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-4",
                "generation_id": 1,
                "job_id": "job-1",
                "event": "progress",
                "payload": {"stage": "separating", "progress": 1.5, "text": ""},
            }
        )
    assert (
        validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-4",
                "generation_id": 1,
                "job_id": "job-1",
                "event": "progress",
                "payload": ProgressEventPayload(stage="separating", progress=0.5, text="50%").to_dict(),
            }
        )["event"]
        == "progress"
    )


def test_p2_windows_case_insensitive_artifact_and_stem_collisions(tmp_path: Path) -> None:
    # Artifacts differing only in case collide on Windows NTFS
    raw_ci_art = _make_bs_roformer_dict()
    dup_art = copy.deepcopy(raw_ci_art["artifacts"][0])
    dup_art["filename"] = dup_art["filename"].upper()
    dup_art["role"] = "config"
    raw_ci_art["artifacts"].append(dup_art)
    with pytest.raises(ContractValidationError) as err_art:
        _ = ModelSpec.from_dict(raw_ci_art)
    assert err_art.value.code == "DUPLICATE_ARTIFACT"

    # Stems differing only in case collide on Windows NTFS
    raw_ci_stems = _make_bs_roformer_dict()
    raw_ci_stems["stems"] = ["Vocals", "vocals"]
    raw_ci_stems["derived_outputs"] = []
    with pytest.raises(ContractValidationError):
        _ = ModelSpec.from_dict(raw_ci_stems)

    # Derived output colliding case-insensitively with stem
    raw_ci_der = _make_bs_roformer_dict()
    raw_ci_der["stems"] = ["Vocals"]
    raw_ci_der["derived_outputs"][0]["name"] = "vocals"
    raw_ci_der["derived_outputs"][0]["sources"] = ["Vocals"]
    with pytest.raises(ContractValidationError) as err_der:
        _ = ModelSpec.from_dict(raw_ci_der)
    assert err_der.value.code == "DERIVED_NAME_COLLISION"

    # JobResult created_files with case-colliding stems/paths
    f1 = ExportedFileInfo(
        stem="Vocals",
        kind="stem",
        path=str(tmp_path / "Vocals.wav"),
        format="WAV 32-bit (Float)",
        sample_rate=44100,
        channels=2,
        duration_samples=44100,
        peak=0.5,
        size_bytes=1024,
    )
    f2 = ExportedFileInfo(
        stem="vocals",
        kind="derived",
        path=str(tmp_path / "vocals.wav"),
        format="WAV 32-bit (Float)",
        sample_rate=44100,
        channels=2,
        duration_samples=44100,
        peak=0.5,
        size_bytes=1024,
    )
    with pytest.raises(ContractValidationError):
        _ = JobResult(
            job_id="job-1",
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
            created_files=(f1, f2),
            existing_files=(),
        )


def test_p1_publish_manifest_rejects_empty_created_files(tmp_path: Path) -> None:
    spec = ModelSpec.from_dict(_make_bs_roformer_dict())
    manifest_dict = {
        "schema_version": 1,
        "job_id": "7f3c9c80-4e1e-4d5a-9b2a-1d2c3e4f5a6b",
        "committed_at": "2026-12-07T18:35:00Z",
        "request_digest": _SAMPLE_SHA,
        "result_compat_digest": _SAMPLE_SHA_2,
        "spec_digest": spec.spec_digest(),
        "model_id": spec.id,
        "revision": spec.revision,
        "resolved_device": "cpu",
        "resolved_options": {"chunk_preset": "auto", "roformer_overlap": 4},
        "input_fingerprint": {"size_bytes": 5000, "sha256": _SAMPLE_SHA},
        "source_sample_rate": 44100,
        "processing_sample_rate": 44100,
        "export_sample_rate": 44100,
        "attenuation_factor": 1.0,
        "created_files": [],
    }

    with pytest.raises(ContractValidationError) as exc_direct:
        _ = PublishManifest(
            schema_version=1,
            job_id="7f3c9c80-4e1e-4d5a-9b2a-1d2c3e4f5a6b",
            committed_at="2026-12-07T18:35:00Z",
            request_digest=_SAMPLE_SHA,
            result_compat_digest=_SAMPLE_SHA_2,
            spec_digest=spec.spec_digest(),
            model_id=spec.id,
            revision=spec.revision,
            resolved_device="cpu",
            resolved_options={"chunk_preset": "auto", "roformer_overlap": 4},
            input_fingerprint=InputFingerprint(size_bytes=5000, sha256=_SAMPLE_SHA),
            source_sample_rate=44100,
            processing_sample_rate=44100,
            export_sample_rate=44100,
            attenuation_factor=1.0,
            created_files=(),
        )
    assert exc_direct.value.code == "INVALID_VALUE"

    with pytest.raises(ContractValidationError) as exc_dict:
        _ = PublishManifest.from_dict(manifest_dict)
    assert exc_dict.value.code == "INVALID_VALUE"


def test_p1_ipc_lifecycle_events_and_response_discrimination(tmp_path: Path) -> None:
    # Reject invalid/unknown fields on lifecycle events
    with pytest.raises(ContractValidationError):
        _ = validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-1",
                "generation_id": 1,
                "job_id": "job-1",
                "event": "stage",
                "payload": {"stage": 123, "unknown": True},
            }
        )

    assert (
        validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-1",
                "generation_id": 1,
                "job_id": "job-1",
                "event": "stage",
                "payload": StageEventPayload(stage="separating", detail="chunk 1/4").to_dict(),
            }
        )["event"]
        == "stage"
    )

    for event_name, valid_payload, bad_payload in [
        (
            "model_loading",
            ModelLoadingEventPayload(model_id="bs-roformer-v1", revision="main", backend_id="roformer").to_dict(),
            {"model_id": "bs-roformer-v1", "revision": "main", "backend_id": "roformer", "extra": 1},
        ),
        (
            "model_loaded",
            ModelLoadedEventPayload(
                model_id="bs-roformer-v1",
                revision="main",
                backend_id="roformer",
                resolved_device="cpu",
                cache_hit=True,
            ).to_dict(),
            {"model_id": "bs-roformer-v1", "revision": "main", "backend_id": "roformer"},
        ),
        (
            "infer_start",
            InferStartEventPayload(input_file=str(tmp_path / "song.wav"), model_id="bs-roformer-v1").to_dict(),
            {"input_file": "", "model_id": "bs-roformer-v1"},
        ),
        (
            "infer_done",
            InferDoneEventPayload(input_file=str(tmp_path / "song.wav"), status="success").to_dict(),
            {"input_file": str(tmp_path / "song.wav"), "status": "Broken"},
        ),
    ]:
        env_ok = {
            "protocol_version": PROTOCOL_VERSION,
            "req_id": "req-1",
            "generation_id": 1,
            "job_id": "job-1",
            "event": event_name,
            "payload": valid_payload,
        }
        assert validate_ipc_envelope(env_ok)["event"] == event_name

        env_bad = dict(env_ok)
        env_bad["payload"] = bad_payload
        with pytest.raises(ContractValidationError):
            _ = validate_ipc_envelope(env_bad)

    # Response envelope requires response_for (unless expected_command provided)
    with pytest.raises(ContractValidationError) as exc_no_disc:
        _ = validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-1",
                "generation_id": 1,
                "job_id": "job-1",
                "status": "success",
                "data": {"garbage": 1},
                "error": None,
            }
        )
    assert exc_no_disc.value.code == "MISSING_FIELD"

    # Reject garbage data for infer and load responses
    with pytest.raises(ContractValidationError):
        _ = validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-1",
                "generation_id": 1,
                "job_id": "job-1",
                "response_for": "infer",
                "status": "success",
                "data": {"garbage": 1},
                "error": None,
            }
        )

    with pytest.raises(ContractValidationError):
        _ = validate_ipc_envelope(
            {
                "protocol_version": PROTOCOL_VERSION,
                "req_id": "req-1",
                "generation_id": 1,
                "job_id": None,
                "response_for": "load",
                "status": "success",
                "data": {"garbage": 1},
                "error": None,
            }
        )

    # Valid load response passes and mismatched expected_command fails
    load_resp = {
        "protocol_version": PROTOCOL_VERSION,
        "req_id": "req-load",
        "generation_id": 1,
        "job_id": None,
        "response_for": "load",
        "status": "success",
        "data": LoadResponseData(
            model_id="bs-roformer-v1",
            revision="main",
            backend_id="roformer",
            resolved_device="cpu",
            backend_runtime_version="1.0.0",
            cache_hit=False,
        ).to_dict(),
        "error": None,
    }
    assert validate_ipc_envelope(load_resp)["response_for"] == "load"
    with pytest.raises(ContractValidationError) as exc_mismatch:
        _ = validate_ipc_envelope(load_resp, expected_command="infer")
    assert exc_mismatch.value.code == "INVALID_ENVELOPE"

    # Valid infer response passes
    vocals = tmp_path / "vocals.wav"
    _ = vocals.write_bytes(b"RIFF")
    job_res = JobResult(
        job_id="job-1",
        status="Finished",
        output_dir=str(tmp_path),
        manifest_path=str(tmp_path / "manifest.json"),
        resolved_device="cpu",
        resolved_options={"precision": "fp32"},
        source_sample_rate=44100,
        processing_sample_rate=44100,
        export_sample_rate=44100,
        attenuation_factor=1.0,
        skipped_existing=False,
        reused_from_job_id=None,
        created_files=(
            ExportedFileInfo(
                stem="vocals",
                kind="stem",
                path=str(vocals),
                format="WAV 32-bit (Float)",
                sample_rate=44100,
                channels=2,
                duration_samples=44100,
                peak=0.75,
                size_bytes=4,
            ),
        ),
        existing_files=(),
    )
    infer_resp = {
        "protocol_version": PROTOCOL_VERSION,
        "req_id": "req-infer",
        "generation_id": 1,
        "job_id": "job-1",
        "response_for": "infer",
        "status": "success",
        "data": job_res.to_dict(),
        "error": None,
    }
    assert validate_ipc_envelope(infer_resp, expected_command="infer")["status"] == "success"


def test_p2_load_command_payload_enforces_load_options_schema() -> None:
    spec = ModelSpec.from_dict(_make_bs_roformer_dict())
    reload_raw = _make_bs_roformer_dict()
    reload_raw["parameter_schema"]["chunk_preset"]["requires_reload"] = True
    reload_spec = ModelSpec.from_dict(reload_raw)

    with pytest.raises(ContractValidationError) as exc_unknown:
        _ = LoadCommandPayload(
            model_spec=spec,
            device_policy=DevicePolicy(requested_device="auto"),
            artifact_policy=ArtifactPolicy(),
            load_options={"unknown": 123},
        )
    assert exc_unknown.value.code == "UNKNOWN_LOAD_OPTION"

    with pytest.raises(ContractValidationError) as exc_bad_prec:
        _ = LoadCommandPayload(
            model_spec=spec,
            device_policy=DevicePolicy(requested_device="auto"),
            artifact_policy=ArtifactPolicy(),
            load_options={"precision": "int4"},
        )
    assert exc_bad_prec.value.code == "INVALID_PARAMETER_VALUE"

    # Non-reload parameter is rejected in load_options even though it exists in spec
    with pytest.raises(ContractValidationError) as exc_non_reload:
        _ = LoadCommandPayload(
            model_spec=reload_spec,
            device_policy=DevicePolicy(requested_device="auto"),
            artifact_policy=ArtifactPolicy(),
            load_options={"roformer_overlap": 4},
        )
    assert exc_non_reload.value.code == "UNKNOWN_LOAD_OPTION"

    valid = LoadCommandPayload(
        model_spec=reload_spec,
        device_policy=DevicePolicy(requested_device="auto"),
        artifact_policy=ArtifactPolicy(),
        load_options={"precision": "fp16", "chunk_preset": "medium"},
    )
    assert valid.load_options["precision"] == "fp16"
    assert valid.load_options["chunk_preset"] == "medium"

