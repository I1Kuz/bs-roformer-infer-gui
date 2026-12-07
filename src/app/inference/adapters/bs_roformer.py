# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownParameterType=false
# pyright: reportMissingImports=false, reportOptionalMemberAccess=false
from __future__ import annotations

import contextlib
import copy
import gc
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, final

from app.core.logging import get_logger
from app.core.validation import ContractValidationError
from app.inference.adapters.base import (
    ModelCapabilities,
    ProgressCallback,
    RawSeparationOutput,
    ResolvedArtifacts,
)
from app.inference.contracts import AdapterState
from app.inference.options import RoFormerOptions, TypedOptions
from app.models.contracts import ModelSource, ModelSpec

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

logger = get_logger(__name__)

# Explicit canonical stem -> allowed config/model output aliases (never arbitrary renames)
_EXPLICIT_STEM_ALIASES: Mapping[str, frozenset[str]] = {
    "vocals": frozenset({"vocals", "vocal"}),
    "instrumental": frozenset({"instrumental", "inst", "accompaniment"}),
    "drums": frozenset({"drums", "drum"}),
    "bass": frozenset({"bass"}),
    "other": frozenset({"other"}),
    "guitar": frozenset({"guitar"}),
    "piano": frozenset({"piano"}),
    "reverb": frozenset({"reverb"}),
    "dry": frozenset({"dry"}),
}

_VALID_LOAD_PRECISIONS = frozenset({"auto", "fp32", "fp16", "bf16"})


def get_hop_length(config: Any) -> int:
    """Extracts the STFT hop length from a BS-RoFormer config object."""
    if hasattr(config, "model") and hasattr(config.model, "stft_hop_length"):
        return int(config.model.stft_hop_length)
    if hasattr(config, "audio") and hasattr(config.audio, "hop_length"):
        return int(config.audio.hop_length)
    if hasattr(config, "model") and hasattr(config.model, "hop_length"):
        return int(config.model.hop_length)
    if hasattr(config, "inference") and hasattr(config.inference, "hop_length"):
        return int(config.inference.hop_length)
    return 512


def get_native_chunk_size(config: Any, hop: int) -> int:
    """Returns the native chunk size from config rounded down to a hop boundary."""
    native = 588800  # 1150 * 512 BS-RoFormer default
    if hasattr(config, "inference") and hasattr(config.inference, "chunk_size") and config.inference.chunk_size:
        native = int(config.inference.chunk_size)
    elif hasattr(config, "audio") and hasattr(config.audio, "chunk_size") and config.audio.chunk_size:
        native = int(config.audio.chunk_size)
    return (native // hop) * hop


def resolve_bs_roformer_chunk_size(config: Any, preset: str, vram_limit: float) -> int:
    """Resolves the effective chunk size in samples from a preset and available VRAM."""
    import torch

    hop = get_hop_length(config)
    native = get_native_chunk_size(config, hop)

    preset_sizes = {
        "small": 352800,
        "medium": 470400,
        "big": native,
        "huge": 705600,
    }

    norm = preset.strip().lower()
    for key, samples in preset_sizes.items():
        if norm.startswith(key):
            target = samples if samples > 0 else native
            return (target // hop) * hop

    chunk = native
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory
        gb = total_memory / (1024**3)
        if 0 < vram_limit < gb:
            gb = float(vram_limit)
        if gb < 4.0:
            chunk = (352800 // hop) * hop
        elif gb < 5.5:
            chunk = (470400 // hop) * hop
        else:
            chunk = native
    return chunk


def resolve_bs_roformer_chunk_size_and_preset(
    config: Any,
    preset: str,
    vram_limit: float,
) -> tuple[int, str]:
    """Resolves both chunk samples and normalized preset name."""
    hop = get_hop_length(config)
    chunk = resolve_bs_roformer_chunk_size(config, preset, vram_limit)
    norm = preset.strip().lower()
    if norm in ("small", "medium", "big", "huge"):
        return chunk, norm
    if chunk == (352800 // hop) * hop:
        return chunk, "small"
    if chunk == (470400 // hop) * hop:
        return chunk, "medium"
    return chunk, "big"


def resolve_stem_mapping(
    expected_stems: tuple[str, ...],
    available_keys: Iterable[str],
) -> dict[str, str]:
    """Matches expected spec stems against model/config output keys using only exact & explicit aliases."""
    avail_list = list(available_keys)
    used_avail: set[str] = set()
    mapping: dict[str, str] = {}

    for stem in expected_stems:
        matched: str | None = None
        if stem in avail_list and stem not in used_avail:
            matched = stem
        else:
            stem_cf = stem.casefold()
            for cand in avail_list:
                if cand not in used_avail and cand.casefold() == stem_cf:
                    matched = cand
                    break
            if matched is None:
                aliases = _EXPLICIT_STEM_ALIASES.get(stem_cf, frozenset())
                for cand in avail_list:
                    if cand not in used_avail and cand.casefold() in aliases:
                        matched = cand
                        break
        if matched is None:
            raise AdapterError(
                "STEM_SET_MISMATCH",
                f"Expected stem {stem!r} not found in model outputs {avail_list}",
                recoverable=False,
            )
        used_avail.add(matched)
        mapping[stem] = matched

    unmatched = [k for k in avail_list if k not in used_avail]
    if unmatched:
        raise AdapterError(
            "STEM_SET_MISMATCH",
            f"Model produced unexpected stem(s) {unmatched} not declared in spec stems {list(expected_stems)}",
            recoverable=False,
        )
    return mapping


def _resolve_precision_for_device(requested_precision: str, resolved_device: str, _torch_mod: Any) -> str:
    req = requested_precision.strip().lower()
    if req not in _VALID_LOAD_PRECISIONS:
        raise ContractValidationError("INVALID_PARAMETER_VALUE", f"Unsupported precision: {requested_precision!r}")

    if resolved_device.startswith("cuda"):
        if req in ("auto", "fp16"):
            return "fp16"
        if req == "fp32":
            return "fp32"
        # BSRoformer uses torch.view_as_complex in STFT/iSTFT, which PyTorch rejects for bfloat16
        raise AdapterError(
            "UNSUPPORTED_PRECISION",
            "BS-RoFormer does not support 'bf16' (PyTorch view_as_complex requires fp16 or fp32)",
            recoverable=False,
        )

    if req in ("auto", "fp32"):
        return "fp32"
    raise AdapterError(
        "UNSUPPORTED_PRECISION",
        f"Precision {req!r} is not supported on device {resolved_device!r}",
        recoverable=False,
    )


@final
class SafeModelWrapper:
    """Pads/trims model chunk outputs and enforces requested precision inside demix_track autocast."""

    def __init__(self, inner: Any, *, device_type: str = "cpu", precision: str = "fp32") -> None:
        import torch

        self._inner: Any = inner
        self._torch = torch
        self._device_type: str = device_type
        self._precision: str = precision

    def __call__(self, part: Any, *args: Any, **kwargs: Any) -> Any:
        torch = self._torch
        expected_len = part.shape[-1]

        if self._device_type == "cuda":
            if self._precision == "fp32":
                with torch.amp.autocast("cuda", enabled=False):  # pyright: ignore[reportPrivateImportUsage]
                    out = self._inner(part.float(), *args, **kwargs)
            elif self._precision == "bf16":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):  # pyright: ignore[reportPrivateImportUsage]
                    out = self._inner(part, *args, **kwargs)
            else:
                with torch.amp.autocast("cuda", dtype=torch.float16):  # pyright: ignore[reportPrivateImportUsage]
                    out = self._inner(part, *args, **kwargs)
        else:
            out = self._inner(part, *args, **kwargs)

        if isinstance(out, (list, tuple)):
            res = out[0]
            if torch.is_tensor(res):
                if res.shape[-1] < expected_len:
                    res = torch.nn.functional.pad(res, (0, expected_len - res.shape[-1]))
                elif res.shape[-1] > expected_len:
                    res = res[..., :expected_len]
            return (res, *out[1:])
        if torch.is_tensor(out):
            if out.shape[-1] < expected_len:
                out = torch.nn.functional.pad(out, (0, expected_len - out.shape[-1]))
            elif out.shape[-1] > expected_len:
                out = out[..., :expected_len]
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class AdapterError(RuntimeError):
    """Structured error raised by a BackendAdapter."""

    def __init__(self, code: str, message: str, *, recoverable: bool = True) -> None:
        super().__init__(message)
        self.code: str = code
        self.message: str = message
        self.recoverable: bool = recoverable


@final
class BsRoformerAdapter:
    """BackendAdapter wrapping bs-roformer-infer with immutable base config and explicit precision."""

    backend_id: str = "bs_roformer_infer"
    supported_architectures: frozenset[str] = frozenset({"bs_roformer"})

    def __init__(self) -> None:
        self._state: AdapterState = AdapterState.UNLOADED
        self._spec: ModelSpec | None = None
        self._model: Any = None
        self._base_config: Any = None
        self._device: Any = None
        self._resolved_device: str = "cpu"
        self._resolved_precision: str = "fp32"
        self._vram_limit_gb: float = 0.0

    @property
    def state(self) -> AdapterState:
        return self._state

    @property
    def resolved_device(self) -> str:
        return self._resolved_device

    @property
    def resolved_precision(self) -> str:
        return self._resolved_precision

    def get_capabilities(self, spec: ModelSpec) -> ModelCapabilities:
        self._check_spec(spec)
        return ModelCapabilities(
            architecture=spec.architecture,
            stems=spec.stems,
            native_sample_rate=spec.audio_contract.native_sample_rate,
            canonical_channels=spec.audio_contract.canonical_channels,
            length_tolerance_samples=spec.audio_contract.length_tolerance_samples,
            supports_cpu=spec.device_support.supports_cpu,
            supports_cuda=spec.device_support.supports_cuda,
        )

    def _check_spec(self, spec: ModelSpec) -> None:
        if spec.backend_id != self.backend_id:
            raise ContractValidationError(
                "UNSUPPORTED_BACKEND",
                f"BsRoformerAdapter cannot handle backend_id={spec.backend_id!r}",
            )
        if spec.architecture not in self.supported_architectures:
            raise ContractValidationError(
                "UNSUPPORTED_BACKEND_ARCHITECTURE",
                f"BsRoformerAdapter cannot handle architecture={spec.architecture!r}",
            )

    def validate(self, spec: ModelSpec, options: TypedOptions, artifacts: ResolvedArtifacts) -> None:
        self._check_spec(spec)
        if not isinstance(options, RoFormerOptions):
            raise ContractValidationError(
                "INVALID_PARAMETER_VALUE",
                f"BsRoformerAdapter requires RoFormerOptions, got {type(options).__name__}",
            )
        if not artifacts.primary_weights.is_file():
            raise AdapterError(
                "MISSING_ARTIFACT",
                f"Primary weights not found at {artifacts.primary_weights}",
                recoverable=False,
            )
        cfg = artifacts.config_file
        if cfg is None:
            cfg_tuple = artifacts.files_by_role.get("config", ())
            cfg = cfg_tuple[0] if cfg_tuple else None
        if cfg is None or not Path(cfg).is_file():
            raise AdapterError(
                "MISSING_ARTIFACT",
                f"Model config file not found for {spec.id}",
                recoverable=False,
            )

    def load(
        self,
        spec: ModelSpec,
        artifacts: ResolvedArtifacts,
        device: str,
        vram_limit_gb: float,
        load_options: TypedOptions,
        progress_cb: ProgressCallback,
        precision: str = "auto",
    ) -> None:
        self._check_spec(spec)
        _ = load_options
        if self._state != AdapterState.UNLOADED:
            self.unload()

        import torch
        import yaml
        from bs_roformer.inference import SafeLoaderWithTuple
        from bs_roformer.utils import get_model_from_config
        from ml_collections import ConfigDict

        cfg_path = artifacts.config_file
        if cfg_path is None:
            cfg_tuple = artifacts.files_by_role.get("config", ())
            cfg_path = cfg_tuple[0] if cfg_tuple else None
        if cfg_path is None or not Path(cfg_path).is_file():
            raise AdapterError("MISSING_ARTIFACT", f"Config file missing for {spec.id}", recoverable=False)

        progress_cb("loading", 0.1, f"Loading {spec.name}...")
        try:
            if device in ("auto", ""):
                resolved_dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
            else:
                if device.startswith("cuda") and not torch.cuda.is_available():
                    raise AdapterError("CUDA_UNAVAILABLE", "CUDA requested but not available", recoverable=False)
                resolved_dev_str = "cuda:0" if device == "cuda" else device

            resolved_prec = _resolve_precision_for_device(precision, resolved_dev_str, torch)

            if vram_limit_gb > 0 and torch.cuda.is_available() and resolved_dev_str.startswith("cuda"):
                total_memory = torch.cuda.get_device_properties(0).total_memory
                limit_bytes = float(vram_limit_gb) * 1024 * 1024 * 1024
                if limit_bytes < total_memory:
                    try:
                        torch.cuda.set_per_process_memory_fraction(limit_bytes / total_memory, 0)
                    except Exception as exc:
                        logger.warning("Failed to set CUDA memory fraction: %s", exc)

            with open(cfg_path, encoding="utf-8") as fh:
                config = ConfigDict(dict(yaml.load(fh, Loader=SafeLoaderWithTuple)))

            # Validate config training stems/target against ModelSpec.stems using explicit alias rules
            training_cfg = getattr(config, "training", None)
            if training_cfg is not None:
                target_instr = getattr(training_cfg, "target_instrument", None)
                if target_instr is not None:
                    cfg_keys = [str(target_instr)]
                else:
                    cfg_keys = [str(s) for s in getattr(training_cfg, "instruments", ())]
                if cfg_keys:
                    _ = resolve_stem_mapping(spec.stems, cfg_keys)

            model = get_model_from_config("bs_roformer", config)

            # Enforce weights_only=True strictly for local models (never fallback to unsafe pickle)
            try:
                state_dict = torch.load(
                    artifacts.primary_weights,
                    map_location=torch.device("cpu"),
                    weights_only=True,
                )
            except Exception as weights_err:
                if spec.source == ModelSource.LOCAL:
                    raise AdapterError(
                        "UNSAFE_CHECKPOINT_PICKLE",
                        f"Local checkpoint requires unsafe pickle loading and was rejected: {weights_err}",
                        recoverable=False,
                    ) from weights_err
                state_dict = torch.load(
                    artifacts.primary_weights,
                    map_location=torch.device("cpu"),
                    weights_only=False,
                )

            _ = model.load_state_dict(state_dict)

            torch_device = torch.device(resolved_dev_str)
            model = model.to(torch_device)
            _ = model.eval()

            self._spec = spec
            self._base_config = copy.deepcopy(config)
            self._model = model
            self._device = torch_device
            self._resolved_device = resolved_dev_str
            self._resolved_precision = resolved_prec
            self._vram_limit_gb = float(vram_limit_gb)
            self._state = AdapterState.READY
            progress_cb("loading", 1.0, "Model loaded")
        except Exception:
            self.unload()
            raise

    def resolve_runtime_options(self, options: TypedOptions) -> tuple[dict[str, int | float | bool | str | None], str]:
        """Resolves dynamic runtime options (from immutable _base_config) and active precision."""
        if not isinstance(options, RoFormerOptions):
            raise ContractValidationError("INVALID_PARAMETER_VALUE", "Expected RoFormerOptions")
        if self._base_config is not None:
            chunk_size, resolved_preset = resolve_bs_roformer_chunk_size_and_preset(
                self._base_config,
                options.chunk_preset,
                self._vram_limit_gb,
            )
        else:
            resolved_preset = options.chunk_preset
            chunk_size = 0
        resolved: dict[str, int | float | bool | str | None] = {
            "chunk_preset": resolved_preset,
            "chunk_samples": int(chunk_size),
            "roformer_overlap": int(options.roformer_overlap),
        }
        return resolved, self._resolved_precision

    def separate(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
        options: TypedOptions,
        progress_cb: ProgressCallback,
    ) -> RawSeparationOutput:
        import numpy as np
        import torch
        from bs_roformer.utils import demix_track

        if self._state == AdapterState.POISONED:
            raise AdapterError("ADAPTER_POISONED", "BsRoformerAdapter is POISONED and must be unloaded", recoverable=True)
        if self._state != AdapterState.READY or self._spec is None or self._model is None or self._base_config is None:
            raise AdapterError("NO_MODEL_LOADED", "BsRoformerAdapter is not loaded", recoverable=True)
        if not isinstance(options, RoFormerOptions):
            raise ContractValidationError("INVALID_PARAMETER_VALUE", "Expected RoFormerOptions")

        expected_sr = self._spec.audio_contract.native_sample_rate
        expected_ch = self._spec.audio_contract.canonical_channels
        if sample_rate != expected_sr:
            raise ContractValidationError(
                "INVALID_SAMPLE_RATE",
                f"Expected sample_rate={expected_sr}, got {sample_rate}",
            )
        if audio.ndim != 2 or audio.shape[1] != expected_ch:
            raise ContractValidationError(
                "INVALID_INPUT_SHAPE",
                f"Expected audio shape (N, {expected_ch}), got {audio.shape}",
            )
        if not np.all(np.isfinite(audio)):
            raise AdapterError("UNSUPPORTED_INPUT", "Input audio contains NaN/Inf", recoverable=False)

        # Zero-signal fast-path guarantees silence -> exact finite zeros without NaN/Inf
        if audio.shape[0] == 0 or float(np.max(np.abs(audio))) == 0.0:
            zero_stems: dict[str, NDArray[np.float32]] = {
                stem: np.zeros((audio.shape[0], expected_ch), dtype=np.float32)
                for stem in self._spec.stems
            }
            return RawSeparationOutput(stems=zero_stems, actual_sample_rate=expected_sr)

        try:
            # Copy immutable base config per invocation so job parameters never leak across jobs
            run_config = copy.deepcopy(self._base_config)
            chunk_size = resolve_bs_roformer_chunk_size(
                run_config,
                options.chunk_preset,
                self._vram_limit_gb,
            )
            hop = get_hop_length(run_config)
            overlap = int(options.roformer_overlap)

            if hasattr(run_config, "inference"):
                run_config.inference.chunk_size = chunk_size
                run_config.inference.num_overlap = overlap
                if hasattr(run_config.inference, "dim_t") and hop:
                    run_config.inference.dim_t = chunk_size // hop
            if hasattr(run_config, "audio"):
                run_config.audio.chunk_size = chunk_size
                if hasattr(run_config.audio, "dim_t") and hop:
                    run_config.audio.dim_t = chunk_size // hop
                if hasattr(run_config.audio, "num_overlap"):
                    run_config.audio.num_overlap = overlap

            progress_cb("separating", 0.0, "Running BS-RoFormer separation")
            mixture = torch.tensor(audio.T, dtype=torch.float32)
            device_type = "cuda" if self._resolved_device.startswith("cuda") else "cpu"
            safe_model = SafeModelWrapper(
                self._model,
                device_type=device_type,
                precision=self._resolved_precision,
            )
            res, _ = demix_track(run_config, safe_model, mixture, self._device, None)

            res_dict: dict[str, Any] = dict(res)
            stem_mapping = resolve_stem_mapping(self._spec.stems, res_dict.keys())
            raw_stems: dict[str, NDArray[np.float32]] = {}
            for expected_stem, res_key in stem_mapping.items():
                arr_np = np.ascontiguousarray(np.asarray(res_dict[res_key].T, dtype=np.float32), dtype=np.float32)
                raw_stems[expected_stem] = arr_np

            progress_cb("separating", 1.0, "Separation complete")
            return RawSeparationOutput(stems=raw_stems, actual_sample_rate=expected_sr)
        except Exception as exc:
            self._state = AdapterState.POISONED
            with contextlib.suppress(Exception):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            msg = str(exc)
            if "out of memory" in msg.lower():
                raise AdapterError("CUDA_OOM", msg, recoverable=False) from exc
            if isinstance(exc, AdapterError):
                raise
            raise AdapterError("INFERENCE_FAILED", msg, recoverable=True) from exc

    def unload(self) -> None:
        had_cuda = self._resolved_device.startswith("cuda")
        self._model = None
        self._base_config = None
        self._device = None
        self._spec = None
        self._resolved_device = "cpu"
        self._resolved_precision = "fp32"
        self._vram_limit_gb = 0.0
        self._state = AdapterState.UNLOADED
        _ = gc.collect()
        if had_cuda:
            with contextlib.suppress(Exception):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
