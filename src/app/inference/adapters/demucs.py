# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownParameterType=false
# pyright: reportMissingImports=false, reportOptionalMemberAccess=false
from __future__ import annotations

import contextlib
import gc
import random
import secrets
from pathlib import Path
from typing import TYPE_CHECKING, Any, final

from app.core.logging import get_logger
from app.core.validation import ContractValidationError
from app.inference.adapters.base import (
    AdapterError,
    ModelCapabilities,
    ProgressCallback,
    RawSeparationOutput,
    ResolvedArtifacts,
    resolve_stem_mapping,
    validate_precision_choice,
)
from app.inference.contracts import AdapterState
from app.inference.options import DemucsOptions, TypedOptions
from app.models.contracts import ModelSource, ModelSpec

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

logger = get_logger(__name__)


def _resolve_demucs_precision(requested_precision: str, resolved_device: str, torch_mod: Any) -> str:
    req = validate_precision_choice(requested_precision)
    if resolved_device.startswith("cuda"):
        if req in ("auto", "fp32"):
            return "fp32"
        if req == "fp16":
            return "fp16"
        is_bf16 = getattr(torch_mod.cuda, "is_bf16_supported", lambda: False)
        if not is_bf16():
            raise AdapterError(
                "UNSUPPORTED_PRECISION",
                f"Precision 'bf16' is not supported on CUDA device {resolved_device!r}",
                recoverable=False,
            )
        return "bf16"

    if req in ("auto", "fp32"):
        return "fp32"
    raise AdapterError(
        "UNSUPPORTED_PRECISION",
        f"Precision {req!r} is not supported on device {resolved_device!r}",
        recoverable=False,
    )


@final
class DemucsAdapter:
    """BackendAdapter for demucs-infer (htdemucs, htdemucs_ft, htdemucs_6s) using local verified artifacts only."""

    backend_id: str = "demucs_infer"
    supported_architectures: frozenset[str] = frozenset({"htdemucs", "htdemucs_ft", "htdemucs_6s"})

    def __init__(self) -> None:
        self._state: AdapterState = AdapterState.UNLOADED
        self._spec: ModelSpec | None = None
        self._bag: Any = None
        self._device: Any = None
        self._resolved_device: str = "cpu"
        self._resolved_precision: str = "fp32"
        self._vram_limit_gb: float = 0.0
        self._max_allowed_segment: float = 7.8

    @property
    def state(self) -> AdapterState:
        return self._state

    @property
    def resolved_device(self) -> str:
        return self._resolved_device

    @property
    def resolved_precision(self) -> str:
        return self._resolved_precision

    @property
    def max_allowed_segment(self) -> float:
        return self._max_allowed_segment

    def _check_spec(self, spec: ModelSpec) -> None:
        if spec.backend_id != self.backend_id:
            raise ContractValidationError(
                "UNSUPPORTED_BACKEND",
                f"DemucsAdapter cannot handle backend_id={spec.backend_id!r}",
            )
        if spec.architecture not in self.supported_architectures:
            raise ContractValidationError(
                "UNSUPPORTED_BACKEND_ARCHITECTURE",
                f"DemucsAdapter cannot handle architecture={spec.architecture!r}",
            )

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

    def validate(self, spec: ModelSpec, options: TypedOptions, artifacts: ResolvedArtifacts) -> None:
        self._check_spec(spec)
        if not isinstance(options, DemucsOptions):
            raise ContractValidationError(
                "INVALID_PARAMETER_VALUE",
                f"DemucsAdapter requires DemucsOptions, got {type(options).__name__}",
            )
        weight_paths = artifacts.files_by_role.get("weights", (artifacts.primary_weights,))
        if not weight_paths:
            raise AdapterError("MISSING_ARTIFACT", f"No weights provided for {spec.id}", recoverable=False)
        for wp in weight_paths:
            if not Path(wp).is_file():
                raise AdapterError("MISSING_ARTIFACT", f"Demucs checkpoint missing at {wp}", recoverable=False)
        if spec.architecture == "htdemucs_ft" and len(weight_paths) != 4:
            raise AdapterError(
                "MISSING_ARTIFACT",
                f"htdemucs_ft requires 4 component checkpoints, got {len(weight_paths)}",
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
        if spec.source == ModelSource.LOCAL:
            raise AdapterError(
                "UNSAFE_CHECKPOINT_PICKLE",
                "Local untrusted checkpoints cannot be loaded with Demucs weights_only=False loader",
                recoverable=False,
            )
        if self._state != AdapterState.UNLOADED:
            self.unload()

        import torch
        from demucs_infer.apply import BagOfModels
        from demucs_infer.states import load_model

        weight_paths = list(artifacts.files_by_role.get("weights", (artifacts.primary_weights,)))
        if not weight_paths or any(not Path(p).is_file() for p in weight_paths):
            raise AdapterError("MISSING_ARTIFACT", f"Demucs checkpoint path missing for {spec.id}", recoverable=False)

        progress_cb("loading", 0.1, f"Loading {spec.name}...")
        try:
            if device in ("auto", ""):
                resolved_dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
            else:
                if device.startswith("cuda") and not torch.cuda.is_available():
                    raise AdapterError("CUDA_UNAVAILABLE", "CUDA requested but not available", recoverable=False)
                resolved_dev_str = "cuda:0" if device == "cuda" else device

            resolved_prec = _resolve_demucs_precision(precision, resolved_dev_str, torch)

            if vram_limit_gb > 0 and torch.cuda.is_available() and resolved_dev_str.startswith("cuda"):
                total_memory = torch.cuda.get_device_properties(0).total_memory
                limit_bytes = float(vram_limit_gb) * 1024 * 1024 * 1024
                if limit_bytes < total_memory:
                    try:
                        torch.cuda.set_per_process_memory_fraction(limit_bytes / total_memory, 0)
                    except Exception as exc:
                        logger.warning("Failed to set CUDA memory fraction: %s", exc)

            loaded_models: list[Any] = []
            for wp in weight_paths:
                loaded_obj = load_model(str(wp))
                if isinstance(loaded_obj, BagOfModels):
                    loaded_models.extend(list(loaded_obj.models))
                else:
                    loaded_models.append(loaded_obj)

            bag_weights: list[list[float]] | None = None
            if spec.architecture == "htdemucs_ft" and len(loaded_models) == 4:
                # 4 specialist checkpoints ordered [drums, bass, other, vocals]
                bag_weights = [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]

            bag = BagOfModels(loaded_models, weights=bag_weights)
            _ = resolve_stem_mapping(spec.stems, [str(s) for s in bag.sources])

            torch_device = torch.device(resolved_dev_str)
            bag = bag.to(torch_device)
            _ = bag.eval()

            max_seg = float(bag.max_allowed_segment)
            if not (max_seg > 0.0 and max_seg < float("inf")):
                max_seg = 7.8

            self._spec = spec
            self._bag = bag
            self._device = torch_device
            self._resolved_device = resolved_dev_str
            self._resolved_precision = resolved_prec
            self._vram_limit_gb = float(vram_limit_gb)
            self._max_allowed_segment = max_seg
            self._state = AdapterState.READY
            progress_cb("loading", 1.0, "Model loaded")
        except Exception:
            self.unload()
            raise

    def resolve_runtime_options(self, options: TypedOptions) -> tuple[dict[str, int | float | bool | str | None], str]:
        if not isinstance(options, DemucsOptions):
            raise ContractValidationError("INVALID_PARAMETER_VALUE", "Expected DemucsOptions")
        if options.segment_sec > self._max_allowed_segment:
            raise ContractValidationError(
                "INVALID_PARAMETER_VALUE",
                f"segment_sec={options.segment_sec} exceeds model max_allowed_segment={self._max_allowed_segment}",
            )
        resolved_seed = int(options.seed) if options.seed is not None else secrets.randbelow(2_147_483_648)
        resolved: dict[str, int | float | bool | str | None] = {
            "segment_sec": float(options.segment_sec),
            "demucs_overlap": float(options.demucs_overlap),
            "shifts": int(options.shifts),
            "seed": resolved_seed,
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
        from demucs_infer.apply import apply_model

        if self._state == AdapterState.POISONED:
            raise AdapterError("ADAPTER_POISONED", "DemucsAdapter is POISONED and must be unloaded", recoverable=True)
        if self._state != AdapterState.READY or self._spec is None or self._bag is None:
            raise AdapterError("NO_MODEL_LOADED", "DemucsAdapter is not loaded", recoverable=True)
        if not isinstance(options, DemucsOptions):
            raise ContractValidationError("INVALID_PARAMETER_VALUE", "Expected DemucsOptions")

        expected_sr = self._spec.audio_contract.native_sample_rate
        expected_ch = self._spec.audio_contract.canonical_channels
        if sample_rate != expected_sr:
            raise ContractValidationError("INVALID_SAMPLE_RATE", f"Expected sample_rate={expected_sr}, got {sample_rate}")
        if audio.ndim != 2 or audio.shape[1] != expected_ch:
            raise ContractValidationError("INVALID_INPUT_SHAPE", f"Expected audio shape (N, {expected_ch}), got {audio.shape}")
        if not np.all(np.isfinite(audio)):
            raise AdapterError("UNSUPPORTED_INPUT", "Input audio contains NaN/Inf", recoverable=False)

        if options.segment_sec > self._max_allowed_segment:
            raise ContractValidationError(
                "INVALID_PARAMETER_VALUE",
                f"segment_sec={options.segment_sec} exceeds model max_allowed_segment={self._max_allowed_segment}",
            )

        if audio.shape[0] == 0 or float(np.max(np.abs(audio))) == 0.0:
            zero_stems: dict[str, NDArray[np.float32]] = {
                stem: np.zeros((audio.shape[0], expected_ch), dtype=np.float32)
                for stem in self._spec.stems
            }
            return RawSeparationOutput(stems=zero_stems, actual_sample_rate=expected_sr)

        try:
            effective_seed = int(options.seed) if options.seed is not None else secrets.randbelow(2_147_483_648)
            # apply_model uses stdlib random.randint for random time shifts; always isolate RNG state
            random.seed(effective_seed)
            _ = torch.manual_seed(effective_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(effective_seed)

            wav = torch.from_numpy(np.ascontiguousarray(audio.T, dtype=np.float32))
            ref = wav.mean(0)
            ref_mean = ref.mean()
            # Guard N == 1 where Bessel-corrected ref.std() returns NaN
            ref_std = ref.std() if ref.numel() > 1 else ref.new_tensor(0.0)
            denom = ref_std + 1e-8
            wav_norm = (wav - ref_mean) / denom

            progress_cb("separating", 0.0, "Running Demucs separation")

            def _apply_cb(info: dict[str, Any]) -> None:
                audio_len = int(info.get("audio_length", 0))
                offset = int(info.get("segment_offset", 0))
                if audio_len > 0:
                    frac = max(0.0, min(1.0, offset / audio_len))
                    progress_cb("separating", frac, f"{int(frac * 100)}%")

            amp_ctx: Any
            if self._resolved_device.startswith("cuda"):
                if self._resolved_precision == "fp16":
                    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16)  # pyright: ignore[reportPrivateImportUsage]
                elif self._resolved_precision == "bf16":
                    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16)  # pyright: ignore[reportPrivateImportUsage]
                else:
                    amp_ctx = torch.amp.autocast("cuda", enabled=False)  # pyright: ignore[reportPrivateImportUsage]
            else:
                amp_ctx = contextlib.nullcontext()

            with amp_ctx, torch.no_grad():
                out = apply_model(
                    self._bag,
                    wav_norm[None],
                    segment=float(options.segment_sec),
                    shifts=int(options.shifts),
                    split=True,
                    overlap=float(options.demucs_overlap),
                    device=self._device,
                    progress=False,
                    callback=_apply_cb,
                )

            out = out * denom.to(out.device) + ref_mean.to(out.device)
            out_cpu = out[0].detach().cpu().numpy()

            bag_sources = [str(s) for s in self._bag.sources]
            res_dict = dict(zip(bag_sources, out_cpu, strict=True))
            stem_mapping = resolve_stem_mapping(self._spec.stems, res_dict.keys())

            raw_stems: dict[str, NDArray[np.float32]] = {}
            for expected_stem, src_key in stem_mapping.items():
                arr_np = np.ascontiguousarray(np.asarray(res_dict[src_key].T, dtype=np.float32), dtype=np.float32)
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
            if isinstance(exc, (AdapterError, ContractValidationError)):
                raise
            raise AdapterError("INFERENCE_FAILED", msg, recoverable=True) from exc

    def unload(self) -> None:
        had_cuda = self._resolved_device.startswith("cuda")
        self._bag = None
        self._device = None
        self._spec = None
        self._resolved_device = "cpu"
        self._resolved_precision = "fp32"
        self._vram_limit_gb = 0.0
        self._max_allowed_segment = 7.8
        self._state = AdapterState.UNLOADED
        _ = gc.collect()
        if had_cuda:
            with contextlib.suppress(Exception):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
