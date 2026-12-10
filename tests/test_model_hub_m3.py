"""M3: per-architecture parameters, presets, precision plumbing, export_stems selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from app.core.validation import ContractValidationError
from app.inference.adapters import RawSeparationOutput
from app.inference.audio_pipeline import AudioPipeline
from app.inference.contracts import (
    ConflictPolicy,
    DevicePolicy,
    ExportPolicy,
    InferenceDevice,
    JobRequestSnapshot,
    compute_result_compat_digest,
)
from app.inference.job_builder import (
    JobPreparationService,
    build_raw_options_for_spec,
    matching_preset_id,
    parse_option_text,
)
from app.inference.options import RoFormerOptions, allowed_precisions, coerce_precision, extract_load_options
from app.inference.protocol import AudioExportFormat
from app.models.catalog import load_builtin_catalog
from app.models.contracts import DerivedOutputSpec, ModelSpec
from app.ui_core.params import (
    compact_overrides,
    extra_param_keys,
    resolve_export_selection,
)
from tests.test_phase3_adapter_and_pipeline import _DeterministicMockAdapter, _make_roformer_spec


def _demucs_spec() -> ModelSpec:
    specs = load_builtin_catalog(None)
    return specs["demucs.htdemucs"]


def _two_stem_spec() -> ModelSpec:
    return _make_roformer_spec(
        spec_id="bs_roformer.two_stem",
        stems=("vocals", "other"),
        derived_outputs=(
            DerivedOutputSpec(name="instrumental", operation="mixture_minus", sources=("vocals",), default_enabled=False),
        ),
    )


def _wav(tmp_path: Path) -> Path:
    data = np.array([[0.6, -0.4], [-0.4, 0.2], [0.25, 0.75], [0.1, 0.1]], dtype=np.float32)
    path = tmp_path / "in.wav"
    sf.write(path, data, 44100, subtype="FLOAT")
    return path


def _run(snap: JobRequestSnapshot, stems: dict[str, Any]) -> Any:
    adapter = _DeterministicMockAdapter(lambda _a, sr: RawSeparationOutput(stems=stems, actual_sample_rate=sr))
    return AudioPipeline().run(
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


# --- export_stems contract -------------------------------------------------------------------------


def test_export_stems_default_request_digest_unchanged(tmp_path: Path) -> None:
    spec = _two_stem_spec()
    inp = _wav(tmp_path)
    prep = JobPreparationService()
    common: dict[str, Any] = {
        "input_file": inp,
        "model_spec": spec,
        "raw_options": {"chunk_preset": "big", "roformer_overlap": 2},
        "base_output_dir": tmp_path / "out",
        "job_id": "job-a",
        "created_at": "2026-01-01T00:00:00Z",
    }
    legacy = prep.prepare_snapshot(**common)
    full = prep.prepare_snapshot(**common, export_stems=("other", "vocals"))
    assert full.export_stems is None  # all stems == default request
    assert full.request_digest == legacy.request_digest
    assert "export_stems" not in legacy.to_dict()

    subset = prep.prepare_snapshot(**common, export_stems=("vocals",))
    assert subset.export_stems == ("vocals",)
    assert subset.request_digest != legacy.request_digest
    restored = JobRequestSnapshot.from_dict(subset.to_dict())
    assert restored.export_stems == ("vocals",)
    assert restored.request_digest == subset.request_digest


def test_export_stems_validation(tmp_path: Path) -> None:
    spec = _two_stem_spec()
    prep = JobPreparationService()
    inp = _wav(tmp_path)
    with pytest.raises(ContractValidationError) as exc:
        _ = prep.prepare_snapshot(input_file=inp, model_spec=spec, base_output_dir=tmp_path, export_stems=("drums",))
    assert exc.value.code == "INVALID_EXPORT_STEMS"
    with pytest.raises(ContractValidationError) as exc2:
        _ = prep.prepare_snapshot(
            input_file=inp, model_spec=spec, base_output_dir=tmp_path, export_stems=(), derived_outputs_enabled=()
        )
    assert exc2.value.code == "INVALID_EXPORT_STEMS"


def test_pipeline_exports_only_selected_stems_but_computes_derived_sources(tmp_path: Path) -> None:
    spec = _two_stem_spec()
    inp = _wav(tmp_path)
    vocals = np.full((4, 2), 0.1, dtype=np.float32)
    other = np.full((4, 2), 0.05, dtype=np.float32)
    snap = JobPreparationService().prepare_snapshot(
        input_file=inp,
        model_spec=spec,
        raw_options={"chunk_preset": "big", "roformer_overlap": 2},
        base_output_dir=tmp_path / "out",
        export_stems=("other",),
        derived_outputs_enabled=("instrumental",),
    )
    res = _run(snap, {"vocals": vocals, "other": other})
    names = sorted(Path(f.path).name for f in res.created_files)
    safe = snap.output_policy.safe_track_stem
    assert names == sorted([f"{safe}_other.wav", f"{safe}_instrumental.wav"])
    # instrumental = mix - vocals although vocals was not exported
    mix, _ = sf.read(inp, dtype="float32", always_2d=True)
    instr, _ = sf.read(Path(res.output_dir) / f"{safe}_instrumental.wav", dtype="float32", always_2d=True)
    assert float(np.max(np.abs(instr - (mix - vocals)))) <= 1e-6


def test_skip_if_compatible_requires_identical_export_selection(tmp_path: Path) -> None:
    spec = _two_stem_spec()
    inp = _wav(tmp_path)
    stems = {"vocals": np.full((4, 2), 0.1, dtype=np.float32), "other": np.full((4, 2), 0.05, dtype=np.float32)}
    prep = JobPreparationService()
    policy = ExportPolicy(format=AudioExportFormat.WAV_32_FLOAT, conflict_policy=ConflictPolicy.SKIP_IF_COMPATIBLE)

    def snap(export: tuple[str, ...] | None) -> JobRequestSnapshot:
        return prep.prepare_snapshot(
            input_file=inp,
            model_spec=spec,
            raw_options={"chunk_preset": "big", "roformer_overlap": 2},
            base_output_dir=tmp_path / "out",
            export_policy=policy,
            export_stems=export,
        )

    first = _run(snap(None), stems)
    assert not first.skipped_existing and first.reused_from_job_id is None
    subset = _run(snap(("vocals",)), stems)
    assert subset.reused_from_job_id is None  # full result must not satisfy a subset request
    again = _run(snap(("vocals",)), stems)
    assert again.reused_from_job_id is not None

    base = snap(None)
    kwargs: dict[str, Any] = {
        "input_fingerprint": base.input_fingerprint,
        "model_id": spec.id,
        "revision": spec.revision,
        "spec_digest": base.spec_digest,
        "resolved_options": {},
        "resolved_device": "cpu",
        "precision": "fp32",
        "seed": None,
        "derived_outputs_enabled": (),
        "export_policy": policy,
        "backend_runtime_version": "1",
    }
    assert compute_result_compat_digest(**kwargs) == compute_result_compat_digest(**kwargs, export_stems=None)
    assert compute_result_compat_digest(**kwargs) != compute_result_compat_digest(**kwargs, export_stems=("vocals",))


# --- precision plumbing ----------------------------------------------------------------------------


def test_device_policy_precision_serialization_and_load_options() -> None:
    auto = DevicePolicy(requested_device=InferenceDevice.CUDA)
    assert "precision" not in auto.to_dict()
    fp16 = DevicePolicy(requested_device=InferenceDevice.CUDA, precision="fp16")
    assert DevicePolicy.from_dict(fp16.to_dict()) == fp16
    with pytest.raises(ContractValidationError):
        _ = DevicePolicy(requested_device=InferenceDevice.CPU, precision="int8")

    spec = _demucs_spec()
    assert extract_load_options(spec, {})["precision"] == "auto"
    assert extract_load_options(spec, {}, precision="bf16")["precision"] == "bf16"


def test_allowed_precisions_by_backend_and_device() -> None:
    assert allowed_precisions("pymss_engine", "cpu", cuda_available=True) == ("auto", "fp32")
    assert allowed_precisions("demucs_infer", "auto", cuda_available=False) == ("auto", "fp32")
    assert "bf16" not in allowed_precisions("pymss_engine", "cuda", cuda_available=True)
    assert "bf16" in allowed_precisions("demucs_infer", "cuda", cuda_available=True)
    assert coerce_precision("bf16", ("auto", "fp16", "fp32")) == "auto"
    assert coerce_precision("fp16", ("auto", "fp16", "fp32")) == "fp16"


# --- per-architecture overrides & presets ----------------------------------------------------------


def test_build_raw_options_applies_valid_overrides_only() -> None:
    spec = _demucs_spec()
    opts = build_raw_options_for_spec(
        spec, overrides={"shifts": 3, "segment_sec": 99.0, "bogus": 1, "seed": 42}
    )
    assert opts["shifts"] == 3
    assert opts["seed"] == 42
    assert "bogus" not in opts
    assert opts.get("segment_sec") != 99.0  # out of range → dropped

    roformer = _make_roformer_spec()
    ropts = build_raw_options_for_spec(roformer, chunk_size_preset="Small", overlap=6, overrides={"roformer_overlap": 2})
    assert ropts["roformer_overlap"] == 6  # shared control wins over stale override
    assert ropts["chunk_preset"] == "small"


def test_parse_option_text_and_preset_matching() -> None:
    spec = _demucs_spec()
    seed = spec.parameter_schema["seed"]
    assert parse_option_text(seed, "Auto") is None
    assert parse_option_text(seed, " 7 ") == 7
    with pytest.raises(ContractValidationError):
        _ = parse_option_text(spec.parameter_schema["shifts"], "abc")
    assert parse_option_text(spec.parameter_schema["demucs_overlap"], "0,5") == 0.5

    for preset in spec.presets:
        opts = build_raw_options_for_spec(spec, overrides=dict(preset.options))
        assert matching_preset_id(spec, opts) == preset.id
    custom = build_raw_options_for_spec(spec, overrides={"shifts": 9, "demucs_overlap": 0.7})
    assert matching_preset_id(spec, custom) is None


def test_overrides_compaction_and_export_selection_helpers() -> None:
    spec = _demucs_spec()
    assert "shifts" in extra_param_keys(spec) and "batch_size" not in extra_param_keys(spec)
    default_shifts = spec.parameter_schema["shifts"].default
    assert compact_overrides(spec, {"shifts": default_shifts, "seed": 5, "bogus": 1}) == {"seed": 5}

    two = _two_stem_spec()
    assert resolve_export_selection(two, None, None) == (None, None)
    assert resolve_export_selection(two, ["vocals", "other"], None) == (None, None)
    assert resolve_export_selection(two, ["other", "drums"], ["instrumental", "gone"]) == (("other",), ("instrumental",))
    # empty export with no derived would write nothing → falls back to all stems
    assert resolve_export_selection(two, [], []) == (None, ())


# --- UI controller params & export selection -------------------------------------------------------


def test_params_panel_edit_validate_preset_and_export(tmp_path: Path) -> None:
    from typing import cast
    from unittest.mock import patch

    from app.inference.artifacts import ArtifactStore
    from app.inference.queue_manager import QueueManager
    from app.models.local_store import LocalModelStore
    from app.models.manager import ModelManager
    from app.storage.settings import SettingsManager
    from app.ui_core.controller import AppController, ControllerError
    from tests.test_webui_controller import FakeQueue

    settings_dir = tmp_path / "settings"
    settings_dir.mkdir(parents=True, exist_ok=True)
    with patch("app.storage.settings.get_settings_dir", return_value=settings_dir):
        sm = SettingsManager()
    sm.settings_file = settings_dir / "settings.json"
    mm = ModelManager(
        artifact_store=ArtifactStore(tmp_path / "store", legacy_cache_dirs=[]),
        local_store=LocalModelStore(tmp_path / "local"),
        include_pymss_catalog=False,
    )
    sm.settings.selected_model = "demucs.htdemucs"
    ctl = AppController(settings_manager=sm, model_manager=mm, queue_manager=cast(QueueManager, cast(object, FakeQueue())))
    try:
        st = ctl.set_param("shifts", 4)
        shifts_row = next(p for p in st["model"]["params"] if p["key"] == "shifts")
        assert shifts_row["value"] == 4

        with pytest.raises(ControllerError) as exc_bad:
            _ = ctl.set_param("shifts", "abc")
        assert exc_bad.value.code == "INVALID_PARAM"
        assert next(p for p in ctl.get_state()["model"]["params"] if p["key"] == "shifts")["value"] == 4

        st2 = ctl.set_param("shifts", 2)
        assert next(p for p in st2["model"]["params"] if p["key"] == "shifts")["value"] == 2
        assert st2["model"]["active_preset"] is None

        first_preset = st2["model"]["presets"][0]["id"]
        st3 = ctl.apply_preset(first_preset)
        assert st3["model"]["active_preset"] == first_preset

        st4 = ctl.set_export(["drums", "vocals"], [])
        assert st4["model"]["export_stems"] == ["drums", "vocals"]
        with pytest.raises(ControllerError) as exc_empty:
            _ = ctl.set_export([], [])
        assert exc_empty.value.code == "EMPTY_EXPORT"
    finally:
        ctl.close()
