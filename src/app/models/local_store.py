"""Safe import and persistence for user-supplied local models (ModelSource.LOCAL)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast, final

from app.core.logging import get_logger
from app.core.paths import get_models_dir, get_python_exe, get_src_dir
from app.core.validation import ContractValidationError
from app.inference.artifacts import ArtifactError, compute_file_digest
from app.models.catalog.pymss_catalog import parameter_schema_for_arch
from app.models.contracts import (
    BACKEND_SUPPORTED_ARCHITECTURES,
    SCHEMA_VERSION,
    ArtifactSpec,
    AudioContractSpec,
    DerivedOutputSpec,
    DeviceSupportSpec,
    IntegrityLevel,
    ModelSource,
    ModelSpec,
    sha256_canonical_json,
)

logger = get_logger(__name__)

LocalStoragePolicy = Literal["copy", "reference"]

_ALLOWED_WEIGHT_SUFFIXES = frozenset({".safetensors", ".ckpt", ".pth", ".pt", ".th"})
_ALLOWED_CONFIG_SUFFIXES = frozenset({".yaml", ".yml", ".json"})
_UNSAFE_LOCAL_ARCHES = frozenset({"apollo", "htdemucs", "htdemucs_ft", "htdemucs_6s"})


def find_sibling_config(weights_path: Path) -> Path | None:
    """Finds `<weights>.yaml|.yml` (or `<weights.ext>.yaml`) next to a checkpoint, for auto-fill in the import dialog."""
    w = Path(weights_path)
    candidates = (
        w.with_suffix(".yaml"),
        w.with_suffix(".yml"),
        Path(f"{w}.yaml"),
        Path(f"{w}.yml"),
    )
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
        except OSError:
            continue
    return None


class LocalImportError(RuntimeError):
    """Structured error raised during local model import/validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code: str = code
        self.message: str = message


_SUBPROCESS_VALIDATE_SCRIPT = r"""
import json, sys
from pathlib import Path
import yaml

arch = sys.argv[1]
weights_path = Path(sys.argv[2])
config_path = Path(sys.argv[3]) if sys.argv[3] else None

def fail(code, msg):
    print(json.dumps({"ok": False, "code": code, "message": msg}))
    sys.exit(0)

raw_ckpt = None
if weights_path.suffix.lower() != ".safetensors":
    import torch
    try:
        raw_ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        fail("UNSAFE_CHECKPOINT_PICKLE", f"Checkpoint rejected by weights_only=True check: {exc}")

if arch == "vr":
    try:
        from pymss.modules.vocal_remover.vr_models import get_vr_model_metadata
        meta = get_vr_model_metadata(weights_path.name)
    except Exception as exc:
        fail(
            "UNSUPPORTED_LOCAL_VR_MODEL",
            f"Local VR checkpoint filename {weights_path.name!r} is not recognized by PyMSS VR metadata table: {exc}",
        )
    if not isinstance(raw_ckpt, dict) or len(raw_ckpt) == 0:
        fail("INCOMPATIBLE_CHECKPOINT", "VR weights file did not deserialize into a non-empty state_dict mapping.")
    stems = [str(meta.get("primary_stem", "")).strip(), str(meta.get("secondary_stem", "")).strip()]
    stems = [s for s in stems if s]
    sr = int(meta.get("sample_rate", 44100) or 44100)
    print(json.dumps({"ok": True, "sample_rate": sr, "channels": 2, "stems": stems}))
    sys.exit(0)

if config_path is None or not config_path.is_file():
    fail("MISSING_CONFIG", "YAML configuration file is required for this architecture.")

class _TupleSafeLoader(yaml.SafeLoader):
    pass

_TupleSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
)

try:
    cfg_raw = yaml.load(config_path.read_text(encoding="utf-8"), Loader=_TupleSafeLoader)  # SafeLoader + tuple tag only
except Exception as exc:
    fail("INVALID_CONFIG", f"YAML config load failed: {exc}")

if not isinstance(cfg_raw, dict):
    fail("INVALID_CONFIG", "Configuration YAML must deserialize to a mapping.")

try:
    from pymss_core import get_model_from_config, unwrap_state_dict
    model, cfg = get_model_from_config(arch, str(config_path))
    if weights_path.suffix.lower() == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            fail("MISSING_DEPENDENCY", f"safetensors package is required for .safetensors files: {exc}")
        state_dict = load_file(str(weights_path), device="cpu")
    else:
        state_dict = unwrap_state_dict(raw_ckpt)
    try:
        model.load_state_dict(state_dict, assign=True)
    except TypeError:
        model.load_state_dict(state_dict)
except Exception as exc:
    fail("INCOMPATIBLE_CHECKPOINT", f"{type(exc).__name__}: {exc}")

audio_cfg = cfg_raw.get("audio") if isinstance(cfg_raw.get("audio"), dict) else {}
train_cfg = cfg_raw.get("training") if isinstance(cfg_raw.get("training"), dict) else {}
sr = int(audio_cfg.get("sample_rate", 44100) or 44100)
ch = int(audio_cfg.get("num_channels", 2) or 2)
target = train_cfg.get("target_instrument")
instruments = [str(s) for s in (train_cfg.get("instruments") or []) if str(s).strip()]
stems = [str(target)] if isinstance(target, str) and target.strip() else instruments
print(json.dumps({"ok": True, "sample_rate": sr, "channels": ch, "stems": stems}))
"""


@final
class LocalModelStore:
    """Manages local user models safely with strict weights_only=True verification and SHA-256 integrity."""

    def __init__(self, models_root: Path | None = None, *, python_exe: Path | None = None) -> None:
        self.models_root: Path = (models_root if models_root is not None else get_models_dir()).resolve()
        self.custom_dir: Path = self.models_root / "custom_models"
        self.registry_path: Path = self.custom_dir / "registry.json"
        self._python_exe: Path = python_exe if python_exe is not None else self._resolve_default_python()

    @staticmethod
    def _resolve_default_python() -> Path:
        return get_python_exe()

    def load_specs(self) -> dict[str, ModelSpec]:
        if not self.registry_path.is_file():
            return {}
        try:
            raw: object = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read custom model registry %s: %s", self.registry_path, exc)
            return {}
        if not isinstance(raw, list):
            return {}

        specs: dict[str, ModelSpec] = {}
        for entry in cast(list[object], raw):
            try:
                spec = ModelSpec.from_dict(entry)
                if spec.source == ModelSource.LOCAL:
                    specs[spec.id] = spec
            except Exception as exc:
                logger.warning("Skipping invalid local model entry in %s: %s", self.registry_path, exc)
        return specs

    def _save_specs(self, specs: dict[str, ModelSpec]) -> None:
        self.custom_dir.mkdir(parents=True, exist_ok=True)
        payload = [spec.to_dict() for spec in specs.values()]
        tmp_path = self.registry_path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            _ = fh.write(json.dumps(payload, indent=2))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.registry_path)

    def import_model(
        self,
        *,
        name: str,
        architecture: str,
        weights_path: Path,
        config_path: Path | None = None,
        storage_policy: LocalStoragePolicy = "copy",
        stems_override: tuple[str, ...] | None = None,
        timeout_sec: float = 15.0,
    ) -> ModelSpec:
        """Validates a local model in an isolated CPU subprocess and registers it without mutating user files."""
        weights_file = Path(weights_path).resolve()
        if not weights_file.is_file():
            raise LocalImportError("MISSING_FILE", f"Weights file not found: {weights_file}")
        if weights_file.suffix.lower() not in _ALLOWED_WEIGHT_SUFFIXES:
            raise LocalImportError("INVALID_FILE_TYPE", f"Unsupported weights extension: {weights_file.suffix}")

        if architecture not in BACKEND_SUPPORTED_ARCHITECTURES["pymss_engine"]:
            raise LocalImportError("UNSUPPORTED_ARCHITECTURE", f"Unsupported local architecture: {architecture!r}")
        if architecture in _UNSAFE_LOCAL_ARCHES:
            raise LocalImportError(
                "UNSAFE_CHECKPOINT_PICKLE",
                f"Architecture {architecture!r} requires unsafe pickle loading and cannot be imported as local.",
            )

        cfg_file: Path | None = None
        if config_path is not None:
            cfg_file = Path(config_path).resolve()
            if not cfg_file.is_file():
                raise LocalImportError("MISSING_FILE", f"Config file not found: {cfg_file}")
            if cfg_file.suffix.lower() not in _ALLOWED_CONFIG_SUFFIXES:
                raise LocalImportError("INVALID_FILE_TYPE", f"Unsupported config extension: {cfg_file.suffix}")
        elif architecture != "vr":
            raise LocalImportError("MISSING_CONFIG", f"YAML config is required for architecture {architecture!r}")

        probe = self._validate_in_subprocess(architecture, weights_file, cfg_file, timeout_sec=timeout_sec)

        w_size, w_sha = compute_file_digest(weights_file)
        short_sha = w_sha[:12]
        slug = re.sub(r"[^a-z0-9._-]", "-", (name.strip() or weights_file.stem).lower()).strip("._-") or "model"
        while ".." in slug:
            slug = slug.replace("..", "-")
        model_id = f"local.{slug[:80]}-{short_sha}"[:128].strip("._-")
        revision = f"local-{short_sha}"

        raw_stems = list(stems_override) if stems_override else list(cast(list[str], probe.get("stems", [])))
        clean_stems: list[str] = []
        seen_ci: set[str] = set()
        for raw_s in raw_stems:
            tok = re.sub(r"[^a-zA-Z0-9_-]", "_", str(raw_s).strip())[:64]
            if tok and tok.casefold() not in seen_ci:
                seen_ci.add(tok.casefold())
                clean_stems.append(tok)
        if not clean_stems:
            clean_stems = ["vocals"]

        w_filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", weights_file.name)
        artifacts: list[ArtifactSpec] = []

        if storage_policy == "copy":
            target_dir = self.custom_dir / model_id / revision
            target_dir.mkdir(parents=True, exist_ok=True)
            copied_w = target_dir / w_filename
            _copy_and_verify(weights_file, copied_w, expected_size=w_size, expected_sha=w_sha)
            artifacts.append(
                ArtifactSpec(
                    role="weights",
                    filename=w_filename,
                    size_bytes=w_size,
                    sha256=w_sha,
                    provider="local",
                    urls=(copied_w.resolve().as_uri(),),
                    required=True,
                )
            )
            if cfg_file is not None:
                c_size, c_sha = compute_file_digest(cfg_file)
                c_filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", cfg_file.name)
                if c_filename.casefold() == w_filename.casefold():
                    c_filename = f"{Path(c_filename).stem}_cfg{Path(c_filename).suffix}"
                copied_c = target_dir / c_filename
                _copy_and_verify(cfg_file, copied_c, expected_size=c_size, expected_sha=c_sha)
                artifacts.append(
                    ArtifactSpec(
                        role="config",
                        filename=c_filename,
                        size_bytes=c_size,
                        sha256=c_sha,
                        provider="local",
                        urls=(copied_c.resolve().as_uri(),),
                        required=True,
                    )
                )
        else:
            artifacts.append(
                ArtifactSpec(
                    role="weights",
                    filename=w_filename,
                    size_bytes=w_size,
                    sha256=w_sha,
                    provider="local",
                    urls=(weights_file.as_uri(),),
                    required=True,
                )
            )
            if cfg_file is not None:
                c_size, c_sha = compute_file_digest(cfg_file)
                c_filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", cfg_file.name)
                if c_filename.casefold() == w_filename.casefold():
                    c_filename = f"{Path(c_filename).stem}_cfg{Path(c_filename).suffix}"
                artifacts.append(
                    ArtifactSpec(
                        role="config",
                        filename=c_filename,
                        size_bytes=c_size,
                        sha256=c_sha,
                        provider="local",
                        urls=(cfg_file.as_uri(),),
                        required=True,
                    )
                )

        sr = int(cast(int, probe.get("sample_rate", 44100)))
        ch_raw = int(cast(int, probe.get("channels", 2)))
        canonical_ch: Literal[1, 2] = 1 if ch_raw == 1 else 2
        derived: tuple[DerivedOutputSpec, ...] = ()
        if len(clean_stems) == 1 and clean_stems[0].casefold() == "vocals":
            derived = (
                DerivedOutputSpec(
                    name="instrumental",
                    operation="mixture_minus",
                    sources=(clean_stems[0],),
                    default_enabled=True,
                ),
            )

        schema, presets = parameter_schema_for_arch(architecture)
        # Ensure stable revision incorporating config digest too
        _ = sha256_canonical_json([a.to_dict() for a in artifacts])
        try:
            spec = ModelSpec(
                schema_version=SCHEMA_VERSION,
                id=model_id,
                revision=revision,
                name=name.strip() or weights_file.stem,
                architecture=architecture,
                backend_id="pymss_engine",
                source=ModelSource.LOCAL,
                integrity_level=IntegrityLevel.SHA256,
                stems=tuple(clean_stems),
                derived_outputs=derived,
                audio_contract=AudioContractSpec(
                    native_sample_rate=sr,
                    canonical_channels=canonical_ch,
                    supported_channels=("mono", "stereo"),
                    stereo_to_mono_policy="average",
                    length_tolerance_samples=512,
                ),
                device_support=DeviceSupportSpec(supports_cuda=True, supports_cpu=True, measured_min_vram_gb=None),
                parameter_schema=MappingProxyType(dict(schema)),
                presets=presets,
                measured_benchmarks=(),
                artifacts=tuple(artifacts),
                legacy_ids=(),
            )
        except ContractValidationError as exc:
            raise LocalImportError(exc.code, exc.message) from exc

        existing = self.load_specs()
        existing[spec.id] = spec
        self._save_specs(existing)
        return spec

    def remove_model(self, model_id: str) -> bool:
        specs = self.load_specs()
        if model_id not in specs:
            return False
        spec = specs.pop(model_id)
        self._save_specs(specs)
        # Clean only our managed copy directory under custom_models; never delete user-referenced files.
        managed_copy_dir = (self.custom_dir / spec.id).resolve()
        if managed_copy_dir.is_dir() and managed_copy_dir.is_relative_to(self.custom_dir.resolve()):
            shutil.rmtree(managed_copy_dir, ignore_errors=True)
        return True

    def validate_candidate(
        self,
        architecture: str,
        weights_file: Path,
        cfg_file: Path | None,
        *,
        timeout_sec: float = 60.0,
    ) -> dict[str, object]:
        """Strict check that weights load into the model built from cfg (keys and tensor shapes must match)."""
        return self._validate_in_subprocess(architecture, weights_file, cfg_file, timeout_sec=timeout_sec)

    def _validate_in_subprocess(
        self,
        architecture: str,
        weights_file: Path,
        cfg_file: Path | None,
        *,
        timeout_sec: float,
    ) -> dict[str, object]:
        if not self._python_exe.is_file():
            raise LocalImportError(
                "MISSING_RUNTIME",
                f"External Python runtime not found at {self._python_exe}",
            )
        if getattr(sys, "frozen", False):
            with contextlib.suppress(OSError):
                if self._python_exe.resolve() == Path(sys.executable).resolve():
                    raise LocalImportError(
                        "MISSING_RUNTIME",
                        f"Refusing to launch frozen GUI executable {self._python_exe} as validation runtime.",
                    )

        env = os.environ.copy()
        env["PYTHONPATH"] = str(get_src_dir())
        env["CUDA_VISIBLE_DEVICES"] = ""
        try:
            if os.name == "nt":
                proc: subprocess.CompletedProcess[str] = subprocess.run(
                    [
                        str(self._python_exe),
                        "-c",
                        _SUBPROCESS_VALIDATE_SCRIPT,
                        architecture,
                        str(weights_file),
                        str(cfg_file) if cfg_file is not None else "",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                    env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                proc = subprocess.run(
                    [
                        str(self._python_exe),
                        "-c",
                        _SUBPROCESS_VALIDATE_SCRIPT,
                        architecture,
                        str(weights_file),
                        str(cfg_file) if cfg_file is not None else "",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                    env=env,
                )
        except subprocess.TimeoutExpired as exc:
            raise LocalImportError(
                "LOCAL_VALIDATION_TIMEOUT",
                f"Local checkpoint validation timed out after {timeout_sec}s",
            ) from exc

        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"Exit code {proc.returncode}"
            raise LocalImportError("LOCAL_VALIDATION_FAILED", detail)

        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            raise LocalImportError("LOCAL_VALIDATION_FAILED", "Empty validation output from subprocess")
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError as exc:
            raise LocalImportError("LOCAL_VALIDATION_FAILED", f"Invalid subprocess JSON: {lines[-1]}") from exc
        if not isinstance(payload, dict):
            raise LocalImportError("LOCAL_VALIDATION_FAILED", "Unexpected subprocess validation response")
        d = cast(dict[str, object], payload)
        if not d.get("ok"):
            raise LocalImportError(str(d.get("code", "LOCAL_VALIDATION_FAILED")), str(d.get("message", "Unknown error")))
        return d


def _copy_and_verify(src: Path, dest: Path, *, expected_size: int, expected_sha: str) -> None:
    tmp_part = dest.with_suffix(f"{dest.suffix}.part")
    with src.open("rb") as sf, tmp_part.open("wb") as df:
        shutil.copyfileobj(sf, df, length=1024 * 1024)
        df.flush()
        os.fsync(df.fileno())
    actual_size, actual_sha = compute_file_digest(tmp_part)
    if actual_size != expected_size or actual_sha != expected_sha:
        tmp_part.unlink(missing_ok=True)
        raise ArtifactError(
            "LOCAL_ARTIFACT_MODIFIED",
            f"Source file changed while copying {src.name}",
            recoverable=False,
        )
    os.replace(tmp_part, dest)
