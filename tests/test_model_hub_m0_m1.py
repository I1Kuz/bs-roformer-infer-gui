"""M0/M1: overlay outside spec_digest, settings sanitization, catalog metadata, target_instrument_override, VRAM."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from app.inference.artifacts import ArtifactStore
from app.models.catalog import load_builtin_catalog
from app.models.catalog.pymss_catalog import load_pymss_catalog, load_pymss_catalog_full
from app.models.contracts import DeviceCompatibility, ModelSpec
from app.models.local_store import LocalModelStore
from app.models.manager import ModelManager, compute_device_compatibility, effective_vram_gb
from app.models.overlay import ModelOverlay, UserOverlayStore, estimate_min_vram_gb, load_recommended
from app.storage.settings import MAX_RECENT_MODELS, SettingsManager

OVERRIDE_ID = "dynamic.pymss_engine.mel_band_roformer.model_mel_band_roformer_ep_0_sdr_11.4805"

# spec_digest values produced by commit a4ea92c (before overlay/override work). A mismatch means every
# user's SKIP_IF_COMPATIBLE cache for that model would be invalidated. Update only together with a
# deliberate pymss catalog bump.
_GOLDEN_DIGESTS: dict[str, str] = {
    "demucs.htdemucs_6s": "1623c1f85d077ef3e8f9d8bcfcb9d4220425266224001d4b62c699413dd4af3d",
    "dynamic.pymss_engine.bs_roformer.model_bs_roformer_ep_317_sdr_12.9755": (
        "3389071ab7670484c0247389882357223b29d556a2fcb34d7c2334c590682d4f"
    ),
    "dynamic.pymss_engine.vr.uvr-denoise": "276a96996dd538e091ef1d98f2bd7965974d68ffc963be47769c331ad81ca784",
}
_GOLDEN_AGGREGATE = "9ad5df3a0b89b1ee31e3a27ee905d3d8fd92f83834779b7533c7c2ff5e3b1831"


def _all_catalog_specs() -> dict[str, ModelSpec]:
    pymss, _ = load_pymss_catalog()
    if not pymss:
        pytest.skip("pymss model_catalog.json not available")
    return {**pymss, **load_builtin_catalog(None)}


def _manager(tmp_path: Path, **kwargs: Any) -> ModelManager:
    store = ArtifactStore(tmp_path / "models" / "artifact_store", legacy_cache_dirs=[])
    local = LocalModelStore(tmp_path / "models" / "custom_models")
    return ModelManager(artifact_store=store, local_store=local, **kwargs)


# --- M0.1 / M0.2: spec_digest stability -------------------------------------------------------------


def test_spec_digest_golden_values_unchanged() -> None:
    specs = _all_catalog_specs()
    for mid, digest in _GOLDEN_DIGESTS.items():
        assert specs[mid].spec_digest() == digest, mid


def test_spec_digest_aggregate_unchanged_except_override_model() -> None:
    specs = _all_catalog_specs()
    h = hashlib.sha256()
    for mid in sorted(specs):
        if mid != OVERRIDE_ID:
            h.update(f"{mid}={specs[mid].spec_digest()}\n".encode())
    assert h.hexdigest() == _GOLDEN_AGGREGATE


def test_overlay_and_user_edits_do_not_change_spec_digest(tmp_path: Path) -> None:
    mm = _manager(tmp_path, include_pymss_catalog=False)
    spec = mm.get_model_spec("demucs.htdemucs_6s")
    assert spec is not None
    before = spec.spec_digest()
    overlay = mm.get_overlay(spec.id)
    assert overlay.estimated_min_vram_gb is not None
    assert "six_stem" in overlay.recommended_tags
    after_spec = mm.get_model_spec(spec.id)
    assert after_spec is not None and after_spec.spec_digest() == before
    assert "recommended_tags" not in after_spec.to_dict()


def test_target_instrument_override_serialization_roundtrip() -> None:
    specs = _all_catalog_specs()
    plain = specs["dynamic.pymss_engine.vr.uvr-denoise"]
    assert "target_instrument_override" not in plain.to_dict()
    ov = specs[OVERRIDE_ID]
    assert ov.target_instrument_override == "Vocals"
    d = ov.to_dict()
    assert d["target_instrument_override"] == "Vocals"
    again = ModelSpec.from_dict(json.loads(json.dumps(d)))
    assert again == ov and again.spec_digest() == ov.spec_digest()
    # v1 dicts without the key (e.g. persisted local_store specs) still load.
    legacy = dict(d)
    del legacy["target_instrument_override"]
    assert ModelSpec.from_dict(legacy).target_instrument_override is None


def test_target_instrument_override_requires_single_stem() -> None:
    spec = _all_catalog_specs()["demucs.htdemucs_6s"]
    d = spec.to_dict()
    d["target_instrument_override"] = "vocals"
    with pytest.raises(Exception, match="exactly one target stem"):
        _ = ModelSpec.from_dict(d)


# --- M1.1 catalog metadata ---------------------------------------------------------------------------


def test_pymss_catalog_metadata_preserved() -> None:
    specs, _cats, extras = load_pymss_catalog_full()
    if not specs:
        pytest.skip("pymss catalog unavailable")
    assert set(extras) == set(specs)
    assert sum(1 for e in extras.values() if e.author) > 300
    assert sum(1 for e in extras.values() if e.publish_date) > 300
    assert any("delimit" in e.notes for e in extras.values())


def test_model_metadata_exposes_overlay_fields(tmp_path: Path) -> None:
    mm = _manager(tmp_path)
    if mm.get_model(OVERRIDE_ID) is None:
        pytest.skip("pymss catalog unavailable")
    meta = mm.get_model("dynamic.pymss_engine.apollo.apollo_lq_mp3_restoration")
    assert meta is not None
    assert meta.author and meta.publish_date
    assert "restoration" in meta.recommended_tags
    assert meta.estimated_min_vram_gb is not None


# --- M1.2 target_instrument_override reaches MSSeparator ----------------------------------------------


def test_pymss_adapter_passes_target_instrument_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pymss = pytest.importorskip("pymss")
    from app.inference.adapters.base import ResolvedArtifacts
    from app.inference.adapters.pymss_adapter import PyMSSAdapter
    from app.inference.options import build_typed_options

    spec = _all_catalog_specs()[OVERRIDE_ID]
    weights = tmp_path / "w.ckpt"
    _ = weights.write_bytes(b"0" * 16)
    cfg = tmp_path / "c.yaml"
    _ = cfg.write_text("audio:\n  chunk_size: 44100\n  sample_rate: 44100\ntraining:\n  target_instrument: vocals\n")

    captured: dict[str, Any] = {}

    class _FakeSep:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            raise RuntimeError("captured")

    monkeypatch.setattr(pymss, "MSSeparator", _FakeSep)
    adapter = PyMSSAdapter()
    opts = build_typed_options(spec, {k: f.default for k, f in spec.parameter_schema.items()})
    arts = ResolvedArtifacts(files_by_role={"weights": (weights,), "config": (cfg,)}, primary_weights=weights, config_file=cfg)
    with pytest.raises(RuntimeError, match="captured"):
        adapter.load(spec, arts, "cpu", 0.0, opts, lambda *_a: None)
    assert captured["target_instrument_override"] == "Vocals"

    plain = _all_catalog_specs()["dynamic.pymss_engine.bs_roformer.model_bs_roformer_ep_317_sdr_12.9755"]
    captured.clear()
    with pytest.raises(RuntimeError, match="captured"):
        adapter.load(plain, arts, "cpu", 0.0, build_typed_options(plain, {}), lambda *_a: None)
    assert "target_instrument_override" not in captured


# --- M1.3 VRAM -----------------------------------------------------------------------------------------


def test_vram_estimates_flag_heavy_models_on_4gb() -> None:
    heavy_mel = estimate_min_vram_gb("mel_band_roformer", 913 * 1024**2)
    heavy_bs = estimate_min_vram_gb("bs_roformer", 640 * 1024**2)
    small = estimate_min_vram_gb("vr", 18 * 1024**2)
    assert heavy_mel is not None and heavy_mel > 4.0
    assert heavy_bs is not None and heavy_bs > 4.0
    assert small is not None and small < 4.0
    assert estimate_min_vram_gb("unknown_arch", 1) is None
    assert estimate_min_vram_gb("mel_band_roformer", 50 * 1024**3) == 24.0


def test_device_compatibility_respects_vram_limit_and_measured_priority() -> None:
    spec = _all_catalog_specs()["dynamic.pymss_engine.bs_roformer.model_bs_roformer_ep_317_sdr_12.9755"]
    ok, _ = compute_device_compatibility(spec, cuda_available=True, vram_gb=12.0, estimated_min_vram_gb=5.0)
    assert ok == DeviceCompatibility.COMPATIBLE
    warn, detail = compute_device_compatibility(
        spec, cuda_available=True, vram_gb=12.0, vram_limit_gb=4.0, estimated_min_vram_gb=5.0
    )
    assert warn == DeviceCompatibility.INSUFFICIENT_VRAM_WARNING
    assert detail is not None and "estimated" in detail
    # Measured on this GPU beats the estimate.
    measured_ok, _ = compute_device_compatibility(
        spec, cuda_available=True, vram_gb=4.0, estimated_min_vram_gb=5.0, measured_min_vram_gb=3.2
    )
    assert measured_ok == DeviceCompatibility.COMPATIBLE
    assert effective_vram_gb(8.0, 0.0) == 8.0
    assert effective_vram_gb(8.0, 16.0) == 8.0
    assert effective_vram_gb(8.0, 6.0) == 6.0


def test_hub_info_reports_vram_source(tmp_path: Path) -> None:
    mm = _manager(tmp_path, include_pymss_catalog=False)
    info = mm.get_model_hub_info("demucs.htdemucs", cuda_available=True, vram_gb=2.0)
    assert info is not None
    assert info.vram.source == "estimate"
    assert info.device_compatibility == DeviceCompatibility.INSUFFICIENT_VRAM_WARNING
    mm.set_measured_vram_provider(lambda mid: 1.5 if mid == "demucs.htdemucs" else None)
    info2 = mm.get_model_hub_info("demucs.htdemucs", cuda_available=True, vram_gb=2.0)
    assert info2 is not None and info2.vram.source == "measured"
    assert info2.device_compatibility == DeviceCompatibility.COMPATIBLE


# --- M1.4 recommended ----------------------------------------------------------------------------------


def test_recommended_loader_skips_unknown_tasks_and_missing_ids(tmp_path: Path) -> None:
    path = tmp_path / "rec.json"
    _ = path.write_text(
        json.dumps({"tasks": {"vocals": ["demucs.htdemucs", "no.such.model", 5], "bogus_task": ["demucs.htdemucs_6s"]}}),
        encoding="utf-8",
    )
    rec = load_recommended(path)
    assert rec == {"demucs.htdemucs": ("vocals",), "no.such.model": ("vocals",)}
    mm = _manager(tmp_path, include_pymss_catalog=False, recommended_path=path)
    assert mm.get_model("no.such.model") is None
    meta = mm.get_model("demucs.htdemucs")
    assert meta is not None and meta.recommended_tags == ["vocals"]
    assert load_recommended(tmp_path / "missing.json") == {}


def test_packaged_recommended_ids_exist_in_catalog() -> None:
    specs = _all_catalog_specs()
    rec = load_recommended()
    assert rec, "packaged recommended.json must not be empty"
    missing = [mid for mid in rec if mid not in specs]
    assert not missing, f"recommended.json references unknown ids: {missing}"


# --- local model edits (overlay) ----------------------------------------------------------------------


def test_user_overlay_store_tolerant_read(tmp_path: Path) -> None:
    store = UserOverlayStore(tmp_path / "ov.json")
    assert store.load() == {}
    _ = store.path.write_text("{not json", encoding="utf-8")
    assert store.load() == {}
    _ = store.path.write_text(
        json.dumps({"overlay_version": 99, "models": {"a": {"display_name": "X", "future_key": 1}, "b": 3}}),
        encoding="utf-8",
    )
    assert store.load() == {"a": ModelOverlay(display_name="X")}
    store.save({"a": ModelOverlay(display_name="Y", description="d"), "empty": ModelOverlay()})
    data = json.loads(store.path.read_text(encoding="utf-8"))
    assert data["models"] == {"a": {"display_name": "Y", "description": "d"}}


# --- M0.3 settings -------------------------------------------------------------------------------------


def _settings_manager(tmp_path: Path, raw: dict[str, object] | None = None) -> SettingsManager:
    settings_dir = tmp_path / "settings"
    settings_dir.mkdir(parents=True, exist_ok=True)
    if raw is not None:
        _ = (settings_dir / "settings.json").write_text(json.dumps(raw), encoding="utf-8")
    with patch("app.storage.settings.get_settings_dir", return_value=settings_dir):
        return SettingsManager()


def test_settings_sanitizes_collections(tmp_path: Path) -> None:
    sm = _settings_manager(
        tmp_path,
        {
            "favorite_models": ["a", "a", "", 5, None, "b"],
            "recent_models": "not-a-list",
            "arch_overrides": {"vr": {"window_size": 1024, "bad": [1], "nan": float("inf")}, "x": 3, "": {"k": 1}},
            "export_stems_by_model": {"m": ["vocals", 3], "n": "x"},
            "derived_outputs_by_model": [],
            "precision": "fp64",
        },
    )
    s = sm.settings
    assert s.favorite_models == ["a", "b"]
    assert s.recent_models == []
    assert s.arch_overrides == {"vr": {"window_size": 1024}}
    assert s.export_stems_by_model == {"m": ["vocals"]}
    assert s.derived_outputs_by_model == {}
    assert s.precision == "auto"
    # Old settings.json without the new keys keeps defaults.
    sm2 = _settings_manager(tmp_path / "old", {"device": "cuda", "overlap": 4})
    assert sm2.settings.favorite_models == [] and sm2.settings.arch_overrides == {}


def test_settings_reconcile_model_ids(tmp_path: Path) -> None:
    sm = _settings_manager(tmp_path)
    sm.settings.favorite_models = ["legacy", "gone", "new"]
    sm.settings.recent_models = ["new", "legacy"]
    sm.settings.export_stems_by_model = {"legacy": ["vocals"], "gone": ["x"]}
    changed = sm.reconcile_model_ids(lambda mid: "new" if mid == "legacy" else mid, {"new"})
    assert changed
    assert sm.settings.favorite_models == ["new"]
    assert sm.settings.recent_models == ["new"]
    assert sm.settings.export_stems_by_model == {"new": ["vocals"]}


def test_settings_favorites_and_recent_helpers(tmp_path: Path) -> None:
    sm = _settings_manager(tmp_path)
    assert sm.toggle_favorite("m1") is True
    assert sm.toggle_favorite("m1") is False
    for i in range(MAX_RECENT_MODELS + 3):
        sm.push_recent(f"m{i}")
    sm.push_recent("m5")
    assert sm.settings.recent_models[0] == "m5"
    assert len(sm.settings.recent_models) == MAX_RECENT_MODELS
    assert sm.settings.recent_models.count("m5") == 1
