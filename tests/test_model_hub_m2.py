"""M2: integrity check, resumable downloads, mirrors, disk space, orphan cleanup, queue, Hub filters/sort/favorites."""

from __future__ import annotations

import builtins
import hashlib
import io
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from app.inference.artifacts import (
    ArtifactError,
    ArtifactStore,
    IntegrityStatus,
    _default_http_downloader,  # pyright: ignore[reportPrivateUsage]
    order_urls_by_mirror,
)
from app.models.catalog.pymss_catalog import parameter_schema_for_arch
from app.models.contracts import (
    SCHEMA_VERSION,
    ArtifactSpec,
    AudioContractSpec,
    DeviceSupportSpec,
    IntegrityLevel,
    ModelSource,
    ModelSpec,
)
from app.models.download_queue import DownloadEvent, DownloadQueue
from app.models.local_store import LocalImportError, LocalModelStore, find_sibling_config
from app.models.manager import ModelManager, ModelMetadata
from app.storage.settings import SettingsManager


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


W_BYTES = b"weights-payload-" * 512
CFG_BYTES = b"audio:\n  chunk_size: 44100\n"


def _spec(
    mid: str = "pymss.m2_item",
    *,
    with_config: bool = True,
    config_sha: bool = False,
    revision: str = "1.0.0",
    urls: tuple[str, ...] = ("https://huggingface.co/x/w.ckpt", "https://www.modelscope.cn/x/w.ckpt"),
) -> ModelSpec:
    schema, presets = parameter_schema_for_arch("bs_roformer")
    arts = [
        ArtifactSpec(role="weights", filename="w.ckpt", size_bytes=len(W_BYTES), sha256=_sha(W_BYTES), provider="t", urls=urls)
    ]
    if with_config:
        arts.append(
            ArtifactSpec(
                role="config",
                filename="c.yaml",
                size_bytes=len(CFG_BYTES) if config_sha else 0,
                sha256=_sha(CFG_BYTES) if config_sha else None,
                provider="t",
                urls=("https://huggingface.co/x/c.yaml",),
            )
        )
    return ModelSpec(
        schema_version=SCHEMA_VERSION,
        id=mid,
        revision=revision,
        name="M2 Item",
        architecture="bs_roformer",
        backend_id="pymss_engine",
        source=ModelSource.BUILTIN if config_sha or not with_config else ModelSource.BACKEND_DYNAMIC,
        integrity_level=IntegrityLevel.SHA256 if (config_sha or not with_config) else IntegrityLevel.SIZE_ONLY,
        stems=("vocals",),
        derived_outputs=(),
        audio_contract=AudioContractSpec(native_sample_rate=44100, canonical_channels=2, supported_channels=("mono", "stereo")),
        device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True),
        parameter_schema=schema,
        presets=presets,
        measured_benchmarks=(),
        artifacts=tuple(arts),
    )


def _dyn_spec(mid: str = "dynamic.pymss_engine.bs_roformer.m2-item", **kw: Any) -> ModelSpec:
    return _spec(mid, revision="dynamic-0123456789ab", **kw)


def _fake_downloader(payloads: dict[str, bytes]) -> Any:
    def _dl(urls: Any, dest_part: Path, progress_cb: Any) -> None:
        name = str(urls[0]).rsplit("/", 1)[-1]
        _ = dest_part.write_bytes(payloads[name])
        if progress_cb is not None:
            progress_cb("downloading", 1.0, "100%")

    return _dl


# --- Verify Integrity -----------------------------------------------------------------------------------


def test_verify_integrity_statuses(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store", legacy_cache_dirs=[], downloader=_fake_downloader({"w.ckpt": W_BYTES, "c.yaml": CFG_BYTES}))
    spec = _dyn_spec()
    assert store.verify_integrity(spec).status == IntegrityStatus.MISSING

    _ = store.resolve(spec, offline_mode=False)
    progress: list[float] = []
    report = store.verify_integrity(spec, progress_cb=lambda _s, p, _d: progress.append(p))
    # Config has no catalog SHA-256 → weights verified, config only size/YAML checked.
    assert report.status == IntegrityStatus.UNVERIFIABLE
    assert {c.filename: c.status for c in report.checks} == {"w.ckpt": "ok", "c.yaml": "unverified"}
    assert progress and progress[-1] == 1.0
    assert report.bytes_hashed == len(W_BYTES)

    model_dir = store._safe_model_rev_dir(spec)  # pyright: ignore[reportPrivateUsage]
    cfg = model_dir / "c.yaml"
    _ = cfg.write_text("- just\n- a list\n", encoding="utf-8")
    assert store.verify_integrity(spec).status == IntegrityStatus.CORRUPTED
    cfg.unlink()
    assert store.verify_integrity(spec).status == IntegrityStatus.PARTIAL

    w = model_dir / "w.ckpt"
    data = bytearray(w.read_bytes())
    data[10] ^= 0xFF
    _ = w.write_bytes(bytes(data))
    corrupted = store.verify_integrity(spec)
    assert corrupted.status == IntegrityStatus.CORRUPTED
    assert any(c.detail == "SHA-256 mismatch" for c in corrupted.checks)


def test_verify_integrity_ok_and_cancel(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store", legacy_cache_dirs=[], downloader=_fake_downloader({"w.ckpt": W_BYTES, "c.yaml": CFG_BYTES}))
    spec = _spec(config_sha=True)
    _ = store.resolve(spec, offline_mode=False)
    assert store.verify_integrity(spec).status == IntegrityStatus.OK
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ArtifactError) as exc:
        _ = store.verify_integrity(spec, cancel_event=cancel)
    assert exc.value.code == "VERIFY_CANCELLED"


def test_verify_integrity_thin_gui_without_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Thin frozen GUI omits PyYAML: valid configs must never be reported as CORRUPTED."""
    import sys

    store = ArtifactStore(
        tmp_path / "store", legacy_cache_dirs=[], downloader=_fake_downloader({"w.ckpt": W_BYTES, "c.yaml": CFG_BYTES})
    )
    spec = _dyn_spec()
    _ = store.resolve(spec, offline_mode=False)

    real_import = builtins.__import__

    def _no_yaml(name: str, *a: Any, **kw: Any) -> Any:
        if name == "yaml" or name.startswith("yaml."):
            raise ModuleNotFoundError("No module named 'yaml'")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _no_yaml)

    # 1) No external runtime available: size checked -> UNVERIFIABLE, never CORRUPTED.
    monkeypatch.setattr("app.inference.artifacts.run_external_python", lambda *_a, **_kw: None)
    no_rt = store.verify_integrity(spec)
    assert no_rt.status == IntegrityStatus.UNVERIFIABLE
    assert {c.filename: c.status for c in no_rt.checks} == {"w.ckpt": "ok", "c.yaml": "unverified"}

    # 2) External runtime available: delegates YAML check to runtime subprocess and detects bad YAML.
    monkeypatch.undo()
    monkeypatch.setattr(builtins, "__import__", _no_yaml)
    monkeypatch.setattr("app.core.paths.get_python_exe", lambda: Path(sys.executable))
    with_rt = store.verify_integrity(spec)
    assert with_rt.status == IntegrityStatus.UNVERIFIABLE
    assert any(c.filename == "c.yaml" and "YAML parsed" in c.detail for c in with_rt.checks)

    cfg = store._safe_model_rev_dir(spec) / "c.yaml"  # pyright: ignore[reportPrivateUsage]
    _ = cfg.write_text("- not-a-mapping\n", encoding="utf-8")
    assert store.verify_integrity(spec).status == IntegrityStatus.CORRUPTED


# --- resumable download + mirrors -----------------------------------------------------------------------


def test_mirror_ordering() -> None:
    urls = ("https://huggingface.co/a", "https://www.modelscope.cn/a")
    assert order_urls_by_mirror(urls, "auto") == urls
    assert order_urls_by_mirror(urls, "modelscope") == (urls[1], urls[0])
    assert order_urls_by_mirror(urls, "huggingface") == urls


@pytest.fixture
def no_requests(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    real_import = builtins.__import__

    def _imp(name: str, *a: Any, **kw: Any) -> Any:
        if name == "requests":
            raise ModuleNotFoundError("No module named 'requests'")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _imp)
    yield


def test_http_download_resumes_with_range_and_falls_back_to_next_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_requests: None
) -> None:
    _ = no_requests
    payload = bytes(range(256)) * 64
    seen: list[tuple[str, str | None]] = []

    class _Resp:
        def __init__(self, data: bytes, status: int, fail_after: int | None) -> None:
            self._buf = io.BytesIO(data)
            self.status = status
            self.headers = {"Content-Length": str(len(data))}
            self._fail_after = fail_after
            self._sent = 0

        def read(self, n: int = 65536) -> bytes:
            if self._fail_after is not None and self._sent >= self._fail_after:
                raise ConnectionResetError("connection dropped")
            chunk = self._buf.read(min(n, 1024))
            self._sent += len(chunk)
            return chunk

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    def _urlopen(req: urllib.request.Request, timeout: int = 60) -> _Resp:
        _ = timeout
        rng = req.get_header("Range")
        seen.append((req.full_url, rng))
        if "mirror-a" in req.full_url:
            return _Resp(payload, 200, fail_after=4096)  # drops mid-stream
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        return _Resp(payload[start:], 206 if rng else 200, fail_after=None)

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen)
    dest = tmp_path / "f.part"
    details: list[str] = []
    _default_http_downloader(
        ["https://mirror-a.test/f", "https://mirror-b.test/f"], dest, lambda _s, _p, d: details.append(d)
    )
    assert dest.read_bytes() == payload
    assert seen[0] == ("https://mirror-a.test/f", None)
    assert seen[1][0] == "https://mirror-b.test/f" and seen[1][1] == "bytes=4096-"
    assert any("mirror-b.test" in d for d in details)


def test_failed_download_keeps_partial_for_resume_but_cancel_discards(tmp_path: Path) -> None:
    attempts: list[int] = []

    def _flaky(urls: Any, dest_part: Path, progress_cb: Any) -> None:
        _ = urls, progress_cb
        have = dest_part.stat().st_size if dest_part.is_file() else 0
        attempts.append(have)
        if not attempts[:-1]:
            with dest_part.open("ab") as f:
                _ = f.write(W_BYTES[:1000])
            raise ArtifactError("ARTIFACT_DOWNLOAD_FAILED", "network down")
        with dest_part.open("ab") as f:
            _ = f.write(W_BYTES[have:])

    store = ArtifactStore(tmp_path / "store", legacy_cache_dirs=[], downloader=_flaky)
    spec = _spec(with_config=False)
    with pytest.raises(ArtifactError):
        _ = store.resolve(spec, offline_mode=False)
    assert store.partial_download_bytes() == 1000
    assert store.pending_download_bytes(spec) == len(W_BYTES) - 1000
    # Startup cleanup keeps recent partials (resume across restarts).
    assert ArtifactStore(tmp_path / "store", legacy_cache_dirs=[]).partial_download_bytes() == 1000
    _ = store.resolve(spec, offline_mode=False)
    assert attempts == [0, 1000]
    assert store.partial_download_bytes() == 0


def test_disk_space_check_blocks_download_and_queue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = ArtifactStore(tmp_path / "store", legacy_cache_dirs=[], downloader=_fake_downloader({"w.ckpt": W_BYTES}))
    mm = ModelManager(artifact_store=store, local_store=LocalModelStore(tmp_path / "local"), include_pymss_catalog=False)
    spec = _spec(with_config=False)
    mm.specs[spec.id] = spec
    mm.models[spec.id] = ModelMetadata(id=spec.id, name=spec.name, category="c", stems=["vocals"], checkpoint="w.ckpt")
    monkeypatch.setattr(store, "free_disk_bytes", lambda: 1024)
    with pytest.raises(ArtifactError) as exc:
        _ = mm.download_model(spec.id)
    assert exc.value.code == "INSUFFICIENT_DISK_SPACE"
    q = DownloadQueue(mm, lambda _e: None)
    try:
        with pytest.raises(ArtifactError):
            _ = q.enqueue([spec.id])
        assert not q.is_busy()
    finally:
        q.close(wait=True)


# --- orphan cache ---------------------------------------------------------------------------------------


def test_orphan_cache_detection_and_delete(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store", legacy_cache_dirs=[], downloader=_fake_downloader({"w.ckpt": W_BYTES}))
    keep = _spec("pymss.keep", with_config=False)
    old_rev = _spec("pymss.keep", with_config=False, revision="0.9.0")
    gone = _spec("pymss.gone", with_config=False)
    for s in (keep, old_rev, gone):
        _ = store.resolve(s, offline_mode=False)
    orphans = store.find_orphan_caches([keep])
    labels = sorted(o.label for o in orphans)
    assert labels == ["pymss_engine/pymss.gone", "pymss_engine/pymss.keep/0.9.0"]
    freed = store.delete_orphan_caches(orphans)
    assert freed == 2 * len(W_BYTES)
    assert store.find_orphan_caches([keep]) == []
    assert store.verify_integrity(keep).status == IntegrityStatus.OK


# --- download queue -------------------------------------------------------------------------------------


class _SlowDownloader:
    def __init__(self) -> None:
        self.release = threading.Event()
        self.started: list[str] = []

    def ensure_disk_space_for(self, model_ids: Any) -> None:
        _ = model_ids

    def download_model(self, model_id: str, *, progress_cb: Any = None, cancel_event: threading.Event | None = None) -> None:
        self.started.append(model_id)
        if progress_cb is not None:
            progress_cb("downloading", 0.5, "50%")
        while not self.release.wait(0.01):
            if cancel_event is not None and cancel_event.is_set():
                raise ArtifactError("DOWNLOAD_CANCELLED", "cancelled")


def _wait(pred: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError("timeout")


def test_download_queue_sequential_and_cancel() -> None:
    dl = _SlowDownloader()
    events: list[DownloadEvent] = []
    q = DownloadQueue(dl, events.append)
    try:
        assert q.enqueue(["a", "b", "c", "a"]) == ["a", "b", "c"]
        _wait(lambda: q.active == "a")
        assert q.pending() == ["b", "c"]
        assert q.cancel("c") is True
        assert q.cancel("a") is True  # active → cancel event
        _wait(lambda: q.active == "b")
        dl.release.set()
        _wait(lambda: not q.is_busy())
        _wait(lambda: any(e.kind == "idle" for e in events))
        done = [(e.model_id, e.outcome) for e in events if e.kind == "done"]
        assert ("c", "cancelled") in done and ("a", "cancelled") in done and ("b", "ok") in done
        assert dl.started == ["a", "b"]
    finally:
        q.close(wait=True)


# --- local import helpers -------------------------------------------------------------------------------


def test_find_sibling_config(tmp_path: Path) -> None:
    w = tmp_path / "model.ckpt"
    _ = w.write_bytes(b"x")
    assert find_sibling_config(w) is None
    _ = (tmp_path / "model.yml").write_text("a: 1\n", encoding="utf-8")
    assert find_sibling_config(w) == tmp_path / "model.yml"
    _ = (tmp_path / "model.yaml").write_text("a: 1\n", encoding="utf-8")
    assert find_sibling_config(w) == tmp_path / "model.yaml"


def test_match_pymss_config_requires_strict_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfgs = {"c.yaml": CFG_BYTES}
    store = ArtifactStore(tmp_path / "store", legacy_cache_dirs=[], downloader=_fake_downloader(cfgs))
    local = LocalModelStore(tmp_path / "local")
    mm = ModelManager(artifact_store=store, local_store=local, include_pymss_catalog=False)
    near = _dyn_spec("dynamic.pymss_engine.bs_roformer.near")
    far = _dyn_spec("dynamic.pymss_engine.bs_roformer.far")
    object.__setattr__(far.artifacts[0], "size_bytes", len(W_BYTES) * 10)
    for s in (near, far):
        mm.specs[s.id] = s
    weights = tmp_path / "user.ckpt"
    _ = weights.write_bytes(W_BYTES)

    assert [s.id for s in mm.config_match_candidates("bs_roformer", len(W_BYTES))] == [near.id, far.id]

    calls: list[str] = []

    def _validate(arch: str, w: Path, cfg: Path | None, *, timeout_sec: float = 60.0) -> dict[str, object]:
        _ = arch, w, timeout_sec
        assert cfg is not None
        calls.append(cfg.name)
        if cfg.name.startswith(near.id):
            raise LocalImportError("INCOMPATIBLE_CHECKPOINT", "size mismatch for layer")
        return {"ok": True}

    monkeypatch.setattr(local, "validate_candidate", _validate)
    match = mm.match_pymss_config("bs_roformer", weights)
    assert match is not None and match.source_model_id == far.id
    assert calls == [f"{near.id}.yaml", f"{far.id}.yaml"]

    monkeypatch.setattr(local, "validate_candidate", lambda *a, **k: (_ for _ in ()).throw(LocalImportError("X", "no")))
    assert mm.match_pymss_config("bs_roformer", weights) is None


# --- Hub GUI --------------------------------------------------------------------------------------------


@pytest.fixture
def tk_root() -> Iterator[Any]:
    import tkinter as tk

    try:
        root = tk.Tk()
        root.withdraw()
    except tk.TclError:
        pytest.skip("No Tk display available")
    yield root
    root.destroy()


def _settings(tmp_path: Path) -> SettingsManager:
    d = tmp_path / "settings"
    d.mkdir(parents=True, exist_ok=True)
    with patch("app.storage.settings.get_settings_dir", return_value=d):
        return SettingsManager()


def test_hub_filters_sorting_favorites_and_busy(tmp_path: Path, tk_root: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.gui.dialogs.model_selector import ModelSelectorDialog

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    store = ArtifactStore(tmp_path / "store", legacy_cache_dirs=[], downloader=_fake_downloader({"w.ckpt": W_BYTES}))
    mm = ModelManager(artifact_store=store, local_store=LocalModelStore(tmp_path / "local"), include_pymss_catalog=False)
    sm = _settings(tmp_path)
    busy: set[str] = {"demucs.htdemucs"}
    dlg = ModelSelectorDialog(
        tk_root, mm, "demucs.htdemucs", settings_manager=sm, busy_model_ids=lambda: busy, offline_mode=False
    )
    try:
        all_ids = dlg.visible_model_ids()
        assert set(all_ids) == {"demucs.htdemucs", "demucs.htdemucs_ft", "demucs.htdemucs_6s"}

        # Recommended filter: htdemucs (plain) is not in recommended.json
        dlg.only_recommended_var.set(True)
        dlg._populate()  # pyright: ignore[reportPrivateUsage]
        assert set(dlg.visible_model_ids()) == {"demucs.htdemucs_ft", "demucs.htdemucs_6s"}
        dlg.only_recommended_var.set(False)

        # Architecture filter
        dlg.arch_var.set("htdemucs_6s")
        dlg._populate()  # pyright: ignore[reportPrivateUsage]
        assert dlg.visible_model_ids() == ["demucs.htdemucs_6s"]
        dlg.arch_var.set("All")

        # Sorting by name asc/desc
        dlg.sort_by("Name")
        names = [mm.get_model(i).name for i in dlg.visible_model_ids()]  # type: ignore[union-attr]
        assert names == sorted(names, key=str.lower)
        dlg.sort_by("Name")
        names_desc = [mm.get_model(i).name for i in dlg.visible_model_ids()]  # type: ignore[union-attr]
        assert names_desc == list(reversed(names))

        # Favorites persist in settings
        _ = dlg.tree.selection_set("demucs.htdemucs_ft")
        dlg._on_toggle_favorite()  # pyright: ignore[reportPrivateUsage]
        assert sm.settings.favorite_models == ["demucs.htdemucs_ft"]
        dlg.only_favorites_var.set(True)
        dlg._populate()  # pyright: ignore[reportPrivateUsage]
        assert dlg.visible_model_ids() == ["demucs.htdemucs_ft"]
        dlg.only_favorites_var.set(False)
        dlg._populate()  # pyright: ignore[reportPrivateUsage]

        # Busy model: delete/verify disabled
        _ = dlg.tree.selection_set("demucs.htdemucs")
        dlg._update_hub_panel()  # pyright: ignore[reportPrivateUsage]
        assert str(dlg.btn_verify["state"]) == "disabled"
        assert str(dlg.btn_delete_cache["state"]) == "disabled"

        # Preset selection is returned on Select
        dlg.preset_var.set(next(iter(dlg.preset_combo["values"])))
        expected_preset = dlg.current_preset_id()
        assert expected_preset is not None
        dlg._on_select()  # pyright: ignore[reportPrivateUsage]
        assert dlg.selected_preset_id == expected_preset
        assert sm.settings.recent_models[0] == "demucs.htdemucs"
    finally:
        if dlg.winfo_exists():
            dlg.destroy()


def test_hub_offline_mode_disables_download(tmp_path: Path, tk_root: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.gui.dialogs.model_selector import ModelSelectorDialog

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    store = ArtifactStore(tmp_path / "store", legacy_cache_dirs=[])
    mm = ModelManager(artifact_store=store, local_store=LocalModelStore(tmp_path / "local"), include_pymss_catalog=False)
    dlg = ModelSelectorDialog(tk_root, mm, "demucs.htdemucs_6s", offline_mode=True)
    try:
        assert str(dlg.btn_download["state"]) == "disabled"
        dlg._on_download()  # pyright: ignore[reportPrivateUsage]
        assert dlg._downloading_model_id is None  # pyright: ignore[reportPrivateUsage]
    finally:
        dlg.destroy()


def test_edit_local_model_updates_overlay_not_digest(tmp_path: Path) -> None:
    from app.models.overlay import UserOverlayStore

    store = ArtifactStore(tmp_path / "store", legacy_cache_dirs=[])
    mm = ModelManager(artifact_store=store, local_store=LocalModelStore(tmp_path / "local"), include_pymss_catalog=False)
    local_spec = ModelSpec.from_dict(
        {
            **_spec(config_sha=True).to_dict(),
            "id": "local.edit-me-0123456789ab",
            "revision": "local-0123456789ab",
            "source": "local",
            "integrity_level": "sha256",
        }
    )
    mm.specs[local_spec.id] = local_spec
    mm.models[local_spec.id] = ModelMetadata(
        id=local_spec.id, name=local_spec.name, category="Custom / Local", stems=["vocals"], checkpoint="w.ckpt", source="local"
    )
    digest = local_spec.spec_digest()
    assert mm.update_local_model_details(local_spec.id, display_name="My Model", description="notes") is True
    meta = mm.get_model(local_spec.id)
    assert meta is not None and meta.name == "My Model" and meta.description == "notes"
    spec_after = mm.get_model_spec(local_spec.id)
    assert spec_after is not None and spec_after.spec_digest() == digest
    saved = UserOverlayStore(store.managed_root.parent / "model_overlays.json").load()
    assert saved[local_spec.id].display_name == "My Model"
    assert mm.update_local_model_details("demucs.htdemucs", display_name="x", description="") is False
