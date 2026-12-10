# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownParameterType=false
# pyright: reportMissingImports=false, reportOptionalMemberAccess=false
from __future__ import annotations

import contextlib
import copy
import gc
import tempfile
from collections.abc import Mapping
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
from app.inference.options import (
    Mdx23cOptions,
    PyMssOptions,
    RoFormerOptions,
    ScNetOptions,
    TypedOptions,
)
from app.models.contracts import ModelSource, ModelSpec

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

logger = get_logger(__name__)

_ROFORMER_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "bs_roformer",
        "mel_band_roformer",
        "bs_roformer_hyperace",
        "bs_conformer",
        "mel_band_conformer",
    }
)

_UNSAFE_PICKLE_ARCHITECTURES: frozenset[str] = frozenset(
    {"apollo", "htdemucs", "demucs", "legacy_demucs", "legacy_tasnet"}
)


def resolve_roformer_chunk_size(config: Any, preset: str, vram_limit: float) -> int:
    """Computes effective RoFormer/Conformer chunk size aligned cleanly to audio.hop_length."""
    import torch

    audio_cfg = getattr(config, "audio", None)
    inf_cfg = getattr(config, "inference", None)
    model_cfg = getattr(config, "model", None)
    raw_native = getattr(audio_cfg, "chunk_size", None) if audio_cfg is not None else None
    if raw_native is None and inf_cfg is not None:
        raw_native = getattr(inf_cfg, "chunk_size", None)
    native_chunk = int(raw_native) if raw_native is not None else 485100

    raw_hop = getattr(audio_cfg, "hop_length", None) if audio_cfg is not None else None
    if raw_hop is None and model_cfg is not None:
        raw_hop = getattr(model_cfg, "stft_hop_length", None) or getattr(model_cfg, "hop_length", None)
    hop_length = max(1, int(raw_hop) if raw_hop is not None else 512)

    preset_key = preset.strip().lower()
    if preset_key == "auto":
        if torch.cuda.is_available():
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            effective_vram = min(total_vram_gb, vram_limit) if vram_limit > 0 else total_vram_gb
            if effective_vram < 4.0:
                target_chunk = 352800
            elif effective_vram < 6.0:
                target_chunk = 470400
            else:
                target_chunk = native_chunk
        else:
            target_chunk = native_chunk
    elif preset_key == "small":
        target_chunk = 352800
    elif preset_key == "medium":
        target_chunk = 470400
    elif preset_key == "big":
        target_chunk = native_chunk
    elif preset_key == "huge":
        target_chunk = 705600
    else:
        target_chunk = native_chunk

    return max(hop_length, (int(target_chunk) // hop_length) * hop_length)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _extract_non_power_of_two_nfft(parsed: Mapping[str, Any]) -> int | None:
    """Returns n_fft when the config declares an FFT size incompatible with CUDA FP16 cuFFT."""
    audio_raw = parsed.get("audio")
    model_raw = parsed.get("model")
    candidates: list[object] = []
    if isinstance(audio_raw, Mapping):
        candidates.append(audio_raw.get("n_fft"))
    if isinstance(model_raw, Mapping):
        candidates.extend((model_raw.get("stft_n_fft"), model_raw.get("n_fft")))
    for raw in candidates:
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 and not _is_power_of_two(raw):
            return raw
    return None


def _prepare_pymss_config_file(config_path: Path, native_sample_rate: int) -> tuple[str, Path | None, int | None]:
    """Ensures YAML configs lacking top-level `audio` expose chunk/hop/sample_rate expected by pymss."""
    import yaml

    class _TupleSafeLoader(yaml.SafeLoader):
        pass

    def _construct_tuple(loader: yaml.SafeLoader, node: yaml.Node) -> tuple[Any, ...]:
        if not isinstance(node, yaml.SequenceNode):
            raise yaml.constructor.ConstructorError(
                "while constructing a python tuple",
                node.start_mark,
                "expected a sequence node",
                node.start_mark,
            )
        return tuple(loader.construct_sequence(node))

    _TupleSafeLoader.add_constructor("tag:yaml.org,2002:python/tuple", _construct_tuple)

    raw_text = config_path.read_text(encoding="utf-8")
    parsed = yaml.load(raw_text, Loader=_TupleSafeLoader)  # SafeLoader + tuple tag only
    if not isinstance(parsed, dict):
        return str(config_path), None, None

    non_pow2_nfft = _extract_non_power_of_two_nfft(parsed)

    audio_raw = parsed.get("audio")
    audio_map = dict(audio_raw) if isinstance(audio_raw, dict) else {}
    changed = not isinstance(audio_raw, dict)

    inf_raw = parsed.get("inference")
    inf_map: dict[str, Any] = dict(inf_raw) if isinstance(inf_raw, dict) else {}
    model_raw = parsed.get("model")
    model_map: dict[str, Any] = dict(model_raw) if isinstance(model_raw, dict) else {}

    inf_chunk = inf_map.get("chunk_size")
    if "chunk_size" not in audio_map and inf_chunk is not None:
        audio_map["chunk_size"] = inf_chunk
        changed = True
    if "hop_length" not in audio_map:
        inferred_hop = model_map.get("stft_hop_length") or model_map.get("hop_length") or model_map.get("hop_size")
        if inferred_hop is not None:
            audio_map["hop_length"] = inferred_hop
            changed = True
    if "sample_rate" not in audio_map:
        audio_map["sample_rate"] = model_map.get("sample_rate") or native_sample_rate
        changed = True

    if not changed:
        return str(config_path), None, non_pow2_nfft

    class _TupleSafeDumper(yaml.SafeDumper):
        pass

    def _represent_tuple(dumper: yaml.SafeDumper, data: tuple[Any, ...]) -> yaml.SequenceNode:
        return dumper.represent_sequence("tag:yaml.org,2002:python/tuple", list(data))

    _TupleSafeDumper.add_representer(tuple, _represent_tuple)

    normalized = dict(parsed)
    normalized["audio"] = audio_map
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        prefix="pymss_norm_",
        encoding="utf-8",
        delete=False,
    ) as tmp_fh:
        _ = yaml.dump(normalized, tmp_fh, Dumper=_TupleSafeDumper, sort_keys=False)
        tmp_path = Path(tmp_fh.name)
    return str(tmp_path), tmp_path, non_pow2_nfft


def _resolve_pymss_precision(
    requested_precision: str,
    resolved_device: str,
    *,
    non_pow2_nfft: int | None = None,
) -> tuple[str, bool]:
    req = validate_precision_choice(requested_precision)
    if resolved_device.startswith("cuda"):
        if non_pow2_nfft is not None:
            if req == "fp16":
                raise AdapterError(
                    "UNSUPPORTED_PRECISION",
                    (
                        f"Precision 'fp16' is not supported for n_fft={non_pow2_nfft} on CUDA "
                        "(cuFFT requires power-of-two sizes for half precision); use Auto or FP32"
                    ),
                    recoverable=False,
                )
            if req in ("auto", "fp32"):
                if req == "auto":
                    logger.info("Using fp32 precision for CUDA model with non-power-of-two n_fft=%d", non_pow2_nfft)
                return "fp32", False
        if req in ("auto", "fp16"):
            return "fp16", True
        if req == "fp32":
            return "fp32", False
        raise AdapterError(
            "UNSUPPORTED_PRECISION",
            f"Precision {req!r} is not supported by pymss CUDA autocast (supported: fp16, fp32)",
            recoverable=False,
        )

    if req in ("auto", "fp32"):
        return "fp32", False
    raise AdapterError(
        "UNSUPPORTED_PRECISION",
        f"Precision {req!r} is not supported on CPU device {resolved_device!r}",
        recoverable=False,
    )


def _verify_safe_local_weights(spec: ModelSpec, weights_path: Path) -> None:
    if spec.architecture in _UNSAFE_PICKLE_ARCHITECTURES:
        raise AdapterError(
            "UNSAFE_CHECKPOINT_PICKLE",
            f"Local untrusted checkpoints are forbidden for architecture {spec.architecture!r}.",
            recoverable=False,
        )
    if weights_path.suffix.lower() == ".safetensors":
        return
    import torch

    try:
        _ = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise AdapterError(
            "UNSAFE_CHECKPOINT_PICKLE",
            f"Local checkpoint rejected by strict weights_only=True guard: {exc}",
            recoverable=False,
        ) from exc


@final
class PyMSSAdapter:
    """Unified BackendAdapter backed by pymss.MSSeparator (offline local-path mode only)."""

    backend_id: str = "pymss_engine"
    supported_architectures: frozenset[str] = frozenset(
        {
            *_ROFORMER_ARCHITECTURES,
            "mdx23c",
            "scnet",
            "bandit",
            "bandit_v2",
            "apollo",
            "vr",
        }
    )

    def __init__(self) -> None:
        self._state: AdapterState = AdapterState.UNLOADED
        self._spec: ModelSpec | None = None
        self._sep: Any = None
        self._base_config: Any = None
        self._config_stem_map: dict[str, str] | None = None
        self._resolved_device: str = "cpu"
        self._resolved_precision: str = "fp32"
        self._use_amp: bool = False
        self._vram_limit_gb: float = 0.0
        self._active_cb: ProgressCallback | None = None

    @property
    def state(self) -> AdapterState:
        return self._state

    @property
    def resolved_device(self) -> str:
        return self._resolved_device

    @property
    def resolved_precision(self) -> str:
        return self._resolved_precision

    def _check_spec(self, spec: ModelSpec) -> None:
        if spec.backend_id != self.backend_id:
            raise ContractValidationError(
                "UNSUPPORTED_BACKEND",
                f"PyMSSAdapter cannot handle backend_id={spec.backend_id!r}",
            )
        if spec.architecture not in self.supported_architectures:
            raise ContractValidationError(
                "UNSUPPORTED_BACKEND_ARCHITECTURE",
                f"PyMSSAdapter cannot handle architecture={spec.architecture!r}",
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
        _ = options
        if not Path(artifacts.primary_weights).is_file():
            raise AdapterError("MISSING_ARTIFACT", f"Weights file missing: {artifacts.primary_weights}", recoverable=False)
        if spec.architecture != "vr" and (
            artifacts.config_file is None or not Path(artifacts.config_file).is_file()
        ):
            raise AdapterError("MISSING_ARTIFACT", f"Config file missing for {spec.id!r}", recoverable=False)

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
        if self._state != AdapterState.UNLOADED:
            self.unload()
        self.validate(spec, load_options, artifacts)

        import torch
        from pymss import MSSeparator

        if spec.source == ModelSource.LOCAL:
            _verify_safe_local_weights(spec, Path(artifacts.primary_weights))

        progress_cb("loading", 0.1, f"Loading {spec.name}...")
        try:
            if device in ("auto", ""):
                resolved_dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
            else:
                if device.startswith("cuda") and not torch.cuda.is_available():
                    raise AdapterError("CUDA_UNAVAILABLE", "CUDA requested but not available", recoverable=False)
                resolved_dev_str = "cuda:0" if device == "cuda" else device

            temp_cfg_path: Path | None = None
            non_pow2_nfft: int | None = None
            try:
                if spec.architecture == "vr":
                    config_arg: str | None = None
                else:
                    assert artifacts.config_file is not None
                    config_arg, temp_cfg_path, non_pow2_nfft = _prepare_pymss_config_file(
                        Path(artifacts.config_file),
                        spec.audio_contract.native_sample_rate,
                    )

                resolved_prec, use_amp = _resolve_pymss_precision(
                    precision, resolved_dev_str, non_pow2_nfft=non_pow2_nfft
                )

                if vram_limit_gb > 0 and torch.cuda.is_available() and resolved_dev_str.startswith("cuda"):
                    total_memory = torch.cuda.get_device_properties(0).total_memory
                    limit_bytes = float(vram_limit_gb) * 1024 * 1024 * 1024
                    if limit_bytes < total_memory:
                        try:
                            torch.cuda.set_per_process_memory_fraction(limit_bytes / total_memory, 0)
                        except Exception as exc:
                            logger.warning("Failed to set CUDA memory fraction: %s", exc)

                inf_params: dict[str, Any] = {
                    "use_amp": use_amp,
                    "normalize": False,
                    "standardize": False,
                }
                if hasattr(load_options, "batch_size"):
                    bs = getattr(load_options, "batch_size", None)
                    if bs is not None:
                        inf_params["batch_size"] = max(1, int(bs))
                _ = inf_params.setdefault("batch_size", 1)

                def _pymss_progress(done: int, total: int, message: str) -> None:
                    if self._active_cb is not None and total > 0:
                        frac = max(0.0, min(1.0, float(done) / float(total)))
                        self._active_cb("separating", frac, str(message))

                sep_kwargs: dict[str, Any] = {}
                if spec.target_instrument_override is not None:
                    sep_kwargs["target_instrument_override"] = spec.target_instrument_override
                sep = MSSeparator(
                    model_type=spec.architecture,
                    model_path=str(artifacts.primary_weights),
                    config_path=config_arg,
                    device="cuda" if resolved_dev_str.startswith("cuda") else "cpu",
                    device_ids=[0],
                    use_tta=bool(getattr(load_options, "tta", False)),
                    progress_callback=_pymss_progress,
                    inference_params=inf_params,
                    **sep_kwargs,
                )
            finally:
                if temp_cfg_path is not None:
                    with contextlib.suppress(OSError):
                        temp_cfg_path.unlink(missing_ok=True)

            config_stem_map: dict[str, str] | None = None
            if spec.architecture != "vr" and hasattr(sep.config, "training"):
                training_cfg = sep.config.training
                target_inst = getattr(training_cfg, "target_instrument", None)
                instruments_raw = getattr(training_cfg, "instruments", None) or ()
                if isinstance(target_inst, str) and target_inst.strip():
                    config_stem_map = resolve_stem_mapping(spec.stems, (target_inst.strip(),))
                elif instruments_raw:
                    declared = tuple(str(item).strip() for item in instruments_raw if str(item).strip())
                    if len(declared) == len(spec.stems):
                        config_stem_map = resolve_stem_mapping(spec.stems, declared)
                    elif len(declared) > len(spec.stems):
                        config_stem_map = resolve_stem_mapping(spec.stems, declared, allow_extra=True)

            self._sep = sep
            self._base_config = copy.deepcopy(sep.config)
            self._config_stem_map = config_stem_map
            self._spec = spec
            self._resolved_device = resolved_dev_str
            self._resolved_precision = resolved_prec
            self._use_amp = use_amp
            self._vram_limit_gb = float(vram_limit_gb)
            self._state = AdapterState.READY
            progress_cb("loading", 1.0, "Model loaded")
        except Exception:
            self.unload()
            raise

    def resolve_runtime_options(
        self,
        options: TypedOptions,
    ) -> tuple[dict[str, int | float | bool | str | None], str]:
        if isinstance(options, RoFormerOptions):
            effective_chunk: int | None = None
            if self._base_config is not None:
                effective_chunk = resolve_roformer_chunk_size(
                    self._base_config, options.chunk_preset, self._vram_limit_gb
                )
            resolved: dict[str, int | float | bool | str | None] = {
                "chunk_preset": options.chunk_preset,
                "roformer_overlap": int(options.roformer_overlap),
                "batch_size": int(options.batch_size),
                "tta": bool(options.tta),
            }
            if effective_chunk is not None:
                resolved["effective_chunk_size"] = effective_chunk
            return resolved, self._resolved_precision

        if isinstance(options, Mdx23cOptions):
            return {
                "chunk_samples": options.chunk_samples,
                "mdx_overlap": options.mdx_overlap,
                "batch_size": int(options.batch_size),
                "tta": bool(options.tta),
            }, self._resolved_precision

        if isinstance(options, ScNetOptions):
            return {
                "chunk_samples": options.chunk_samples,
                "scnet_overlap": options.scnet_overlap,
                "batch_size": int(options.batch_size),
                "tta": bool(options.tta),
            }, self._resolved_precision

        if isinstance(options, PyMssOptions):
            return {
                "chunk_samples": options.chunk_samples,
                "overlap_steps": options.overlap_steps,
                "window_size": int(options.window_size),
                "aggression": int(options.aggression),
                "batch_size": int(options.batch_size),
                "tta": bool(options.tta),
            }, self._resolved_precision

        raise ContractValidationError("INVALID_PARAMETER_VALUE", f"Unsupported options type: {type(options).__name__}")

    def _apply_optional_chunk_overlap(
        self,
        cfg: Any,
        params: dict[str, Any],
        chunk_samples: int | None,
        overlap_steps: int | None,
    ) -> None:
        audio_cfg = getattr(cfg, "audio", None)
        inf_cfg = getattr(cfg, "inference", None)
        orig_chunk_raw = getattr(audio_cfg, "chunk_size", None) if audio_cfg is not None else None
        if orig_chunk_raw is None and inf_cfg is not None:
            orig_chunk_raw = getattr(inf_cfg, "chunk_size", None)
        orig_chunk = max(1, int(orig_chunk_raw) if orig_chunk_raw is not None else 485100)

        if chunk_samples is not None:
            chunk = max(1, int(chunk_samples))
            params["chunk_size"] = chunk
        else:
            chunk = orig_chunk

        if overlap_steps is not None:
            ov = max(1, int(overlap_steps))
            params["overlap_size"] = max(0, chunk - max(1, chunk // ov))
        elif chunk_samples is not None and inf_cfg is not None:
            # Recompute overlap relative to new chunk_size so stale base_config overlap_size cannot exceed chunk
            num_ov_raw = getattr(inf_cfg, "num_overlap", None)
            if isinstance(num_ov_raw, int) and not isinstance(num_ov_raw, bool) and num_ov_raw >= 1:
                params["overlap_size"] = max(0, chunk - max(1, chunk // int(num_ov_raw)))
            else:
                orig_ov_raw = getattr(inf_cfg, "overlap_size", None)
                if isinstance(orig_ov_raw, (int, float)) and not isinstance(orig_ov_raw, bool) and orig_chunk > 0:
                    ratio = max(0.0, min(0.95, float(orig_ov_raw) / float(orig_chunk)))
                    params["overlap_size"] = min(max(0, chunk - 1), max(0, round(chunk * ratio)))

    def _build_per_call_params(self, cfg: Any, options: TypedOptions) -> dict[str, Any]:
        params: dict[str, Any] = {
            "use_amp": self._use_amp,
            "normalize": False,
            "standardize": False,
        }
        if isinstance(options, RoFormerOptions):
            chunk = resolve_roformer_chunk_size(cfg, options.chunk_preset, self._vram_limit_gb)
            ov = max(1, int(options.roformer_overlap))
            params["chunk_size"] = chunk
            params["overlap_size"] = max(0, chunk - max(1, chunk // ov))
            params["batch_size"] = max(1, int(options.batch_size))
        elif isinstance(options, Mdx23cOptions):
            params["batch_size"] = max(1, int(options.batch_size))
            self._apply_optional_chunk_overlap(cfg, params, options.chunk_samples, options.mdx_overlap)
        elif isinstance(options, ScNetOptions):
            params["batch_size"] = max(1, int(options.batch_size))
            self._apply_optional_chunk_overlap(cfg, params, options.chunk_samples, options.scnet_overlap)
        elif isinstance(options, PyMssOptions):
            params["batch_size"] = max(1, int(options.batch_size))
            self._apply_optional_chunk_overlap(cfg, params, options.chunk_samples, options.overlap_steps)
            if self._spec is not None and self._spec.architecture == "vr":
                params["window_size"] = int(options.window_size)
                params["aggression"] = int(options.aggression)
        return params

    def separate(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
        options: TypedOptions,
        progress_cb: ProgressCallback,
    ) -> RawSeparationOutput:
        import numpy as np
        import torch

        if self._state == AdapterState.POISONED:
            raise AdapterError("ADAPTER_POISONED", "PyMSSAdapter is POISONED and must be unloaded", recoverable=True)
        if self._state != AdapterState.READY or self._sep is None or self._spec is None or self._base_config is None:
            raise AdapterError("NO_MODEL_LOADED", "PyMSSAdapter is not loaded", recoverable=True)

        expected_sr = self._spec.audio_contract.native_sample_rate
        expected_ch = self._spec.audio_contract.canonical_channels
        if sample_rate != expected_sr:
            raise ContractValidationError("INVALID_SAMPLE_RATE", f"Expected sample_rate={expected_sr}, got {sample_rate}")
        if audio.ndim != 2 or audio.shape[1] != expected_ch:
            raise ContractValidationError(
                "INVALID_INPUT_SHAPE", f"Expected audio shape (N, {expected_ch}), got {audio.shape}"
            )
        if not np.all(np.isfinite(audio)):
            raise AdapterError("UNSUPPORTED_INPUT", "Input audio contains NaN/Inf", recoverable=False)

        if audio.shape[0] == 0 or float(np.max(np.abs(audio))) == 0.0:
            zero_stems: dict[str, NDArray[np.float32]] = {
                stem: np.zeros((audio.shape[0], expected_ch), dtype=np.float32)
                for stem in self._spec.stems
            }
            return RawSeparationOutput(stems=zero_stems, actual_sample_rate=expected_sr)

        self._active_cb = progress_cb
        try:
            cfg = copy.deepcopy(self._base_config)
            params = self._build_per_call_params(cfg, options)
            use_tta = bool(getattr(options, "tta", False))
            self._sep.use_tta = use_tta
            if self._spec.architecture == "vr":
                self._sep.model.enable_tta = use_tta
                self._sep.model.batch_size = max(1, int(getattr(options, "batch_size", 2)))
                self._sep.model.use_amp = bool(self._use_amp)
                if hasattr(options, "window_size"):
                    self._sep.model.window_size = int(getattr(options, "window_size", 512))
                if hasattr(options, "aggression"):
                    self._sep.model.aggressiveness["value"] = float(getattr(options, "aggression", 5)) / 100.0
            self._sep.config = self._sep.update_inference_params(cfg, params)

            # MSSeparator.separate expects channel-first (channels, samples) float32
            mix_ch_first = np.ascontiguousarray(audio.T, dtype=np.float32)
            if self._spec.architecture == "vr":
                req_stems: list[str] | None = None
            elif self._config_stem_map:
                req_stems = [self._config_stem_map[s] for s in self._spec.stems]
            else:
                req_stems = list(self._spec.stems)

            raw_res = self._sep.separate(mix_ch_first, pbar=False, stems=req_stems)
            stem_mapping = resolve_stem_mapping(
                self._spec.stems,
                raw_res.keys(),
                allow_extra=(self._spec.architecture == "vr"),
            )
            stems: dict[str, NDArray[np.float32]] = {}
            for exp_stem, src_key in stem_mapping.items():
                arr = np.asarray(raw_res[src_key], dtype=np.float32)
                if arr.ndim == 1:
                    arr = np.column_stack((arr, arr)) if expected_ch == 2 else arr[:, np.newaxis]
                elif arr.ndim == 2 and arr.shape[1] == 1 and expected_ch == 2:
                    arr = np.repeat(arr, 2, axis=1)
                stems[exp_stem] = np.ascontiguousarray(arr, dtype=np.float32)
            progress_cb("separating", 1.0, "Separation complete")
            return RawSeparationOutput(stems=stems, actual_sample_rate=expected_sr)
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
        finally:
            self._active_cb = None

    def unload(self) -> None:
        had_cuda = self._resolved_device.startswith("cuda")
        if self._sep is not None:
            with contextlib.suppress(Exception):
                self._sep.close()
        self._sep = None
        self._base_config = None
        self._config_stem_map = None
        self._spec = None
        self._resolved_device = "cpu"
        self._resolved_precision = "fp32"
        self._use_amp = False
        self._vram_limit_gb = 0.0
        self._active_cb = None
        self._state = AdapterState.UNLOADED
        _ = gc.collect()
        if had_cuda:
            with contextlib.suppress(Exception):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
