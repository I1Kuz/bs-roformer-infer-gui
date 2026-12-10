"""Toolkit-independent AI Audio Lab controller for WebView2 UI."""

from __future__ import annotations

import contextlib
import dataclasses
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, cast, final

from app.audio.scanner import SUPPORTED_EXTENSIONS, scan_audio_files
from app.audio_engine.contracts import MixerSessionRequest, TrackSource
from app.audio_lab.contracts import (
    ADDON_DSP_OPERATIONS,
    DSP_OPERATIONS,
    AudioAnalysisReport,
    DspStepSpec,
    analysis_warning_codes,
)
from app.audio_lab.dsp_schema import (
    ADDON_OP_REQUIREMENTS,
    ALL_RULES,
    DELIVERY_PROFILES,
    dsp_schema_for_ui,
    lossy_headroom_warning,
)
from app.audio_lab.mastering_plan import suggest_mastering_plan
from app.audio_lab.runner import (
    DspSubprocessResult,
    StemMasterSubprocessResult,
    run_analyze_subprocess,
    run_dsp_subprocess,
    run_stem_master_subprocess,
)
from app.audio_lab.stem_mastering import build_stem_master_plan
from app.core.logging import get_logger
from app.core.validation import ContractValidationError
from app.inference.chain_runner import (
    ChainExecutionError,
    ChainProgressEvent,
    ChainRunner,
    ChainTrackResult,
    build_session_from_chain_result,
)
from app.inference.chains import (
    ChainSpec,
    DspStep,
    inspect_chain_steps,
    load_builtin_chains,
    validate_chain_spec,
)
from app.inference.contracts import AudioExportFormat
from app.inference.queue_manager import QueueManager
from app.models.manager import ModelManager
from app.storage.settings import SettingsManager
from app.ui_core.errors import ControllerError, Emit
from app.ui_core.mixer import MixerController

logger = get_logger(__name__)

AnalyzeRunner = Callable[..., AudioAnalysisReport]
DspRunner = Callable[..., DspSubprocessResult]
StemMasterRunner = Callable[..., StemMasterSubprocessResult]
AddonReady = Callable[[str], bool]
ChainRunnerFactory = Callable[[QueueManager, ModelManager, Any], ChainRunner]


def _default_chain_runner_factory(
    queue_manager: QueueManager,
    model_manager: ModelManager,
    settings: Any,
) -> ChainRunner:
    return ChainRunner(queue_manager=queue_manager, model_manager=model_manager, settings=settings)


@final
class LabController:
    """Thread-safe controller owning Track Analysis, Quick DSP, and Chain presets/execution."""

    def __init__(
        self,
        *,
        settings_manager: SettingsManager,
        model_manager: ModelManager,
        queue_manager: QueueManager,
        mixer_controller: MixerController,
        emit: Emit | None = None,
        builtin_chains_path: Path | None = None,
        analyze_fn: AnalyzeRunner = run_analyze_subprocess,
        dsp_fn: DspRunner = run_dsp_subprocess,
        chain_runner_factory: ChainRunnerFactory | None = None,
        stem_master_fn: StemMasterRunner = run_stem_master_subprocess,
        addon_ready: AddonReady | None = None,
    ) -> None:
        self._lock: threading.RLock = threading.RLock()
        self.settings_manager: SettingsManager = settings_manager
        self.settings = settings_manager.settings
        self.model_manager: ModelManager = model_manager
        self.queue_manager: QueueManager = queue_manager
        self.mixer_controller: MixerController = mixer_controller
        self._emit_fn: Emit | None = emit
        self._builtin_chains_path: Path | None = builtin_chains_path
        self._analyze_fn: AnalyzeRunner = analyze_fn
        self._dsp_fn: DspRunner = dsp_fn
        self._stem_master_fn: StemMasterRunner = stem_master_fn
        self._addon_ready: AddonReady | None = addon_ready
        self._master_running: bool = False
        self._master_error: str = ""
        self._last_master: dict[str, Any] | None = None
        self._master_cancel: threading.Event | None = None
        self._chain_runner_factory: ChainRunnerFactory = (
            chain_runner_factory if chain_runner_factory is not None else _default_chain_runner_factory
        )

        self._closing: bool = False
        self._analyzing: bool = False
        self._analyze_seq: int = 0
        self._analyze_cancel: threading.Event | None = None
        self._analysis_file: str = ""
        self._analysis_report: AudioAnalysisReport | None = None
        self._analysis_error: str = ""

        self._dsp_running: bool = False
        self._dsp_error: str = ""
        self._last_dsp_output: str = ""

        self._chain_running: bool = False
        self._chain_cancel: threading.Event | None = None
        self._chain_progress: dict[str, Any] | None = None
        self._chain_results: list[ChainTrackResult] = []
        self._chain_name: str = ""
        self._chain_error: str = ""
        self._last_prog_emit: float = 0.0

    def set_emitter(self, emit: Emit | None) -> None:
        self._emit_fn = emit

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        fn = self._emit_fn
        if fn is None:
            return
        try:
            fn(kind, payload)
        except Exception:
            logger.debug("Lab emit failed for %s", kind, exc_info=True)

    # ------------------------------------------------------------------
    # State Serialization
    # ------------------------------------------------------------------

    @staticmethod
    def _report_to_dict(report: AudioAnalysisReport | None) -> dict[str, Any] | None:
        if report is None:
            return None
        d = report.to_dict()
        d["warnings"] = analysis_warning_codes(report)
        d["bpm_uncertain"] = report.bpm_confidence < 0.25
        return d

    def state(self) -> dict[str, Any]:
        with self._lock:
            results_out: list[dict[str, Any]] = []
            for idx, tr in enumerate(self._chain_results):
                results_out.append(
                    {
                        "index": idx,
                        "input_file": str(tr.input_file),
                        "input_name": tr.input_file.name,
                        "final_output": str(tr.final_output),
                        "output_name": tr.final_output.name,
                        "manifest_path": str(tr.manifest_path),
                        "intermediates_count": len(tr.intermediate_files),
                        "steps": [rec.to_dict() for rec in tr.step_records],
                    }
                )
            return {
                "analyzing": self._analyzing,
                "analysis_file": self._analysis_file,
                "analysis_error": self._analysis_error,
                "report": self._report_to_dict(self._analysis_report),
                "dsp_running": self._dsp_running,
                "dsp_error": self._dsp_error,
                "last_dsp_output": self._last_dsp_output,
                "chain_running": self._chain_running,
                "chain_progress": dict(self._chain_progress) if self._chain_progress is not None else None,
                "chain_name": self._chain_name,
                "chain_error": self._chain_error,
                "chain_results": results_out,
                "lab_batch_by_stage": bool(self.settings.lab_batch_by_stage),
                "lab_keep_intermediate": bool(self.settings.lab_keep_intermediate),
                "output_folder": self.settings.output_folder,
                "dsp_operations": list(DSP_OPERATIONS),
                "master_running": self._master_running,
                "master_error": self._master_error,
                "last_master": dict(self._last_master) if self._last_master is not None else None,
                "delivery_profiles": [p.to_dict() for p in DELIVERY_PROFILES],
            }

    def set_addon_checker(self, addon_ready: AddonReady | None) -> None:
        self._addon_ready = addon_ready

    def missing_addons(self, steps: Iterable[DspStepSpec]) -> list[str]:
        """Add-on ids needed by ``steps`` that are not installed (empty when every step can run)."""
        missing: list[str] = []
        for step in steps:
            if step.operation not in ADDON_DSP_OPERATIONS:
                continue
            addon = ADDON_OP_REQUIREMENTS[step.operation]
            ready = self._addon_ready(addon) if self._addon_ready is not None else False
            if not ready and addon not in missing:
                missing.append(addon)
        return missing

    @staticmethod
    def missing_step_files(steps: Iterable[DspStepSpec]) -> list[str]:
        """Reference / plugin paths used by ``steps`` that do not exist (VST3 bundles may be folders)."""
        missing: list[str] = []
        for step in steps:
            for key, rule in ALL_RULES.get(step.operation, {}).items():
                if rule.kind != "path" or key not in step.params:
                    continue
                ref = Path(str(step.params[key]))
                ok = ref.is_file() or (key == "plugin_path" and ref.is_dir())
                if not ok and str(ref) not in missing:
                    missing.append(str(ref))
        return missing

    def _require_step_files(self, steps: Iterable[DspStepSpec]) -> None:
        missing = self.missing_step_files(steps)
        if missing:
            raise ControllerError("FILE_NOT_FOUND", f"File not found: {missing[0]}")

    def _require_addons(self, steps: Iterable[DspStepSpec]) -> None:
        missing = self.missing_addons(steps)
        if missing:
            raise ControllerError(
                "ADDON_NOT_INSTALLED",
                f"Install the add-on(s) first (Models > Add-ons): {', '.join(missing)}",
            )

    # ------------------------------------------------------------------
    # Mastering (schema, auto-suggest, stem mastering, send mix)
    # ------------------------------------------------------------------

    def dsp_schema(self) -> dict[str, Any]:
        lang = str(getattr(self.settings, "language", "en") or "en")
        return dsp_schema_for_ui("uk" if lang.startswith("uk") else "en")

    def _resolve_stem(self, model_id: str, stem: str) -> tuple[str, bool]:
        """Maps a suggested stem onto the installed model's real stem names; False when the model is unknown."""
        spec = self.model_manager.get_model_spec(model_id)
        if spec is None:
            return stem, False
        stems = tuple(spec.stems)
        if stem in stems or not stems:
            return stem, True
        return stems[0], True

    def suggest_mastering(self, profile_id: str = "streaming", *, allow_ai: bool = True) -> dict[str, Any]:
        with self._lock:
            report = self._analysis_report
        if report is None:
            raise ControllerError("NO_ANALYSIS", "Analyze a track first, then ask for a mastering suggestion")
        try:
            sugg = suggest_mastering_plan(report, profile_id=str(profile_id), allow_ai_restoration=bool(allow_ai))
        except ContractValidationError as exc:
            raise ControllerError("INVALID_PROFILE", str(exc)) from exc
        out = sugg.to_dict()
        steps_out: list[dict[str, Any]] = []
        unavailable: list[str] = []
        for raw in sugg.steps:
            step = dict(raw)
            if step.get("kind") == "separate":
                stem, known = self._resolve_stem(str(step["model_id"]), str(step["stem_selector"]))
                if not known:
                    unavailable.append(str(step["step_id"]))
                    continue
                step["stem_selector"] = stem
            steps_out.append(step)
        out["steps"] = steps_out
        out["unavailable_steps"] = unavailable
        out["reasons"] = [r for r in sugg.reasons if r["step_id"] not in unavailable]
        return out

    def check_delivery(self, export_format: str, ceiling_dbtp: float) -> dict[str, Any]:
        return {"lossy_headroom_warning": lossy_headroom_warning(str(export_format), float(ceiling_dbtp))}

    def _job_stems(self, job_id: str) -> tuple[Path, dict[str, Path], str]:
        job = next((j for j in self.queue_manager.jobs if j.id == job_id), None)
        if job is None:
            raise ControllerError("JOB_NOT_FOUND", f"Unknown job id: {job_id!r}")
        if job.result is None:
            raise ControllerError("NO_STEMS", "This job has no finished stems yet")
        stems: dict[str, Path] = {}
        for info in (*job.result.created_files, *job.result.existing_files):
            cand = Path(info.path)
            if cand.is_file() and info.stem not in stems:
                stems[str(info.stem)] = cand
        # Complement outputs (e.g. "instrumental" = mixture minus vocals) would double-count energy.
        if len(stems) > 2:
            _ = stems.pop("instrumental", None)
        if len(stems) < 2:
            raise ControllerError("NOT_ENOUGH_STEMS", "Stem mastering needs a job with at least two stems")
        original = Path(job.input_file)
        spec = self.model_manager.get_model_spec(job.model_id)
        return original, stems, spec.name if spec is not None else job.model_id

    def stem_master_job(self, job_id: str, profile_id: str = "streaming") -> dict[str, Any]:
        """Masters a finished multi-stem job stem-by-stem in the background; opens the result in the mixer."""
        original, stems, model_name = self._job_stems(str(job_id))
        try:
            plan = build_stem_master_plan(stems.keys(), str(profile_id))
        except (ContractValidationError, ValueError) as exc:
            raise ControllerError("INVALID_PROFILE", str(exc)) from exc
        stems_plan = cast_dict(plan["stems"])
        stem_steps = {
            name: [DspStepSpec.from_dict(item) for item in cast_list(cast_dict(entry)["steps"])]
            for name, entry in stems_plan.items()
        }
        bus_steps = [DspStepSpec.from_dict(item) for item in cast_list(plan["bus"])]
        out_dir = Path(self.settings.output_folder or str(next(iter(stems.values())).parent))
        out_path = out_dir / f"{original.stem}__stem_master.wav"
        proc_dir = out_dir / f"{original.stem}__stem_master_stems"

        with self._lock:
            if self._master_running:
                raise ControllerError("MASTER_BUSY", "A mastering job is already running")
            self._master_running = True
            self._master_error = ""
            cancel_ev = threading.Event()
            self._master_cancel = cancel_ev
            snap = self.state()
        self._emit("lab", snap)

        def _worker() -> None:
            try:
                res = self._stem_master_fn(
                    stems,
                    stem_steps,
                    bus_steps,
                    out_path,
                    processed_dir=proc_dir,
                    original_path=original if original.is_file() else None,
                    cancel_event=cancel_ev,
                )
            except Exception as exc:
                with self._lock:
                    self._master_running = False
                    self._master_error = "" if cancel_ev.is_set() else str(exc)
                    out_snap = self.state()
                self._emit("lab", out_snap)
                if not cancel_ev.is_set() and not self._closing:
                    self._emit("error", {"message": str(exc)})
                return
            m = res.master
            summary = {
                "kind": "stem_master",
                "output_path": str(m.output_path),
                "integrated_lufs": m.integrated_lufs,
                "true_peak_dbtp": m.true_peak_dbtp,
                "input_integrated_lufs": m.input_integrated_lufs,
                "duration_sec": m.duration_sec,
                "profile": plan["profile"],
                "stems": {k: str(v) for k, v in res.processed_stems.items()},
            }
            with self._lock:
                self._master_running = False
                self._last_master = summary
                out_snap = self.state()
            self._emit("lab", out_snap)
            if self._closing:
                return
            tracks: list[TrackSource] = []
            if original.is_file():
                tracks.append(TrackSource(track_id="original", label=f"Original ({original.name})", kind="original", path=str(original)))
            tracks.append(TrackSource(track_id="master", label="Stem Master", kind="stem", path=str(m.output_path)))
            try:
                _ = self.mixer_controller.open_session(
                    MixerSessionRequest(
                        title=original.stem,
                        model_name=f"Stem Master · {model_name}",
                        tracks=tuple(tracks),
                        attenuation_factor=level_match_factor(m.input_integrated_lufs, m.integrated_lufs),
                    ),
                    default_save_dir=str(m.output_path.parent),
                )
            except Exception as exc:
                logger.warning("Could not open stem master in mixer: %s", exc)

        threading.Thread(target=_worker, name="webui-lab-stem-master", daemon=True).start()
        return {"output_path": str(out_path), "plan": plan}

    def cancel_master(self) -> dict[str, Any]:
        with self._lock:
            if self._master_cancel is not None:
                self._master_cancel.set()
            snap = self.state()
        return snap

    def send_mix_to_lab(self) -> dict[str, Any]:
        """Renders the mixer's current balance to 32-bit float WAV and analyzes it in the LAB."""
        mstate = self.mixer_controller.state()
        title = str(mstate.get("title") or "mix").strip() or "mix"
        if Path(title).suffix.lower() in SUPPORTED_EXTENSIONS:
            title = Path(title).stem
        safe = "".join(ch if ch.isalnum() or ch in " -_." else "_" for ch in title)[:80].strip() or "mix"
        out_dir = Path(self.settings.output_folder) if self.settings.output_folder else Path(str(mstate.get("default_save_dir") or "."))
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"{safe}__mix_for_master.wav"
        exported = self.mixer_controller.export_mix(str(target), AudioExportFormat.WAV_32_FLOAT.value)
        snap = self.analyze(str(exported["path"]))
        return {"path": exported["path"], "lab": snap}

    def update_settings(
        self,
        *,
        batch_by_stage: object | None = None,
        keep_intermediate: object | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if batch_by_stage is not None:
                if not isinstance(batch_by_stage, bool):
                    raise ControllerError("INVALID_SETTING", "batch_by_stage must be a boolean")
                self.settings.lab_batch_by_stage = batch_by_stage
            if keep_intermediate is not None:
                if not isinstance(keep_intermediate, bool):
                    raise ControllerError("INVALID_SETTING", "keep_intermediate must be a boolean")
                self.settings.lab_keep_intermediate = keep_intermediate
            self.settings_manager.save()
            snap = self.state()
        self._emit("lab", snap)
        return snap

    # ------------------------------------------------------------------
    # Track Analysis & Quick DSP
    # ------------------------------------------------------------------

    def analyze(self, path: str, *, force: bool = False) -> dict[str, Any]:
        raw = str(path).strip()
        if not raw:
            raise ControllerError("FILE_NOT_FOUND", "Audio file path is required")
        file_path = Path(raw)
        if not file_path.is_file():
            raise ControllerError("FILE_NOT_FOUND", f"Audio file not found: {file_path}")

        with self._lock:
            if self._analyze_cancel is not None:
                self._analyze_cancel.set()
            self._analyze_seq += 1
            seq = self._analyze_seq
            cancel_ev = threading.Event()
            self._analyze_cancel = cancel_ev
            self._analyzing = True
            self._analysis_file = str(file_path)
            self._analysis_error = ""
            snap = self.state()

        self._emit("lab", snap)

        def _worker() -> None:
            try:
                report = self._analyze_fn(file_path, force=force, cancel_event=cancel_ev)
            except Exception as exc:
                with self._lock:
                    if seq != self._analyze_seq or self._closing or cancel_ev.is_set():
                        return
                    self._analyzing = False
                    self._analysis_error = str(exc)
                    out_snap = self.state()
                self._emit("lab", out_snap)
                self._emit("error", {"message": str(exc)})
                return

            with self._lock:
                if seq != self._analyze_seq or self._closing or cancel_ev.is_set():
                    return
                self._analyzing = False
                self._analysis_error = ""
                self._analysis_report = report
                out_snap = self.state()
            self._emit("lab", out_snap)

        threading.Thread(target=_worker, name="webui-lab-analyze", daemon=True).start()
        return snap

    def analyze_job(self, job_id: str) -> dict[str, Any]:
        job = next((j for j in self.queue_manager.jobs if j.id == job_id), None)
        if job is None:
            raise ControllerError("JOB_NOT_FOUND", f"Unknown job id: {job_id!r}")
        target_path = Path(job.input_file) if job.input_file else Path("")
        if job.result is not None:
            for info in (*job.result.created_files, *job.result.existing_files):
                cand = Path(info.path)
                if cand.is_file():
                    target_path = cand
                    break
        if not str(target_path) or not target_path.is_file():
            raise ControllerError("FILE_NOT_FOUND", f"Job {job_id} has no existing audio file to analyze")
        return self.analyze(str(target_path))

    def run_quick_dsp(
        self,
        path: str,
        steps_raw: list[dict[str, Any]],
        *,
        output_dir: str | None = None,
        open_in_mixer: bool = True,
    ) -> dict[str, Any]:
        raw = str(path).strip()
        in_path = Path(raw)
        if not raw or not in_path.is_file():
            raise ControllerError("FILE_NOT_FOUND", f"Audio file not found: {in_path}")
        if not steps_raw:
            raise ControllerError("EMPTY_STEPS", "Select at least one DSP operation")
        try:
            steps = [DspStepSpec.from_dict(s) for s in steps_raw]
        except ContractValidationError as exc:
            raise ControllerError("INVALID_DSP", str(exc)) from exc
        except Exception as exc:
            raise ControllerError("INVALID_DSP", str(exc)) from exc

        self._require_addons(steps)
        self._require_step_files(steps)
        out_base = Path((output_dir or self.settings.output_folder or str(in_path.parent)).strip())
        out_path = out_base / f"{in_path.stem}__dsp.wav"

        with self._lock:
            if self._dsp_running:
                raise ControllerError("DSP_BUSY", "A Quick DSP job is already running")
            self._dsp_running = True
            self._dsp_error = ""
        self._emit("lab", self.state())

        try:
            res = self._dsp_fn(in_path, steps, out_path, export_format=AudioExportFormat.WAV_24)
        except Exception as exc:
            with self._lock:
                self._dsp_running = False
                self._dsp_error = str(exc)
            self._emit("lab", self.state())
            raise ControllerError("DSP_FAILED", str(exc)) from exc

        with self._lock:
            self._dsp_running = False
            self._last_dsp_output = str(res.output_path)
            snap = self.state()
        self._emit("lab", snap)

        if open_in_mixer:
            req = MixerSessionRequest(
                title=in_path.stem,
                model_name="Quick DSP",
                tracks=(
                    TrackSource(track_id="original", label=f"Original ({in_path.name})", kind="original", path=str(in_path)),
                    TrackSource(
                        track_id="dsp",
                        label=f"DSP ({res.output_path.name})",
                        kind="stem",
                        path=str(res.output_path),
                    ),
                ),
                attenuation_factor=level_match_factor(res.input_integrated_lufs, res.integrated_lufs),
            )
            _ = self.mixer_controller.open_session(req, default_save_dir=str(res.output_path.parent))

        return {
            "output_path": str(res.output_path),
            "sample_rate": res.sample_rate,
            "duration_sec": res.duration_sec,
            "integrated_lufs": res.integrated_lufs,
            "true_peak_dbtp": res.true_peak_dbtp,
            "steps_applied": res.steps_applied,
            "input_integrated_lufs": res.input_integrated_lufs,
            "level_match_factor": level_match_factor(res.input_integrated_lufs, res.integrated_lufs),
        }

    # ------------------------------------------------------------------
    # Chain Presets, CRUD & Validation
    # ------------------------------------------------------------------

    def _load_all_chains(self) -> tuple[list[ChainSpec], list[ChainSpec]]:
        builtins = load_builtin_chains(self._builtin_chains_path)
        users: list[ChainSpec] = []
        for item in self.settings.user_chains:
            with contextlib.suppress(Exception):
                users.append(ChainSpec.from_dict(item, builtin=False))
        return builtins, users

    def _validation_dict(self, chain: ChainSpec) -> dict[str, Any]:
        offline = bool(self.settings.offline_mode)
        statuses, _step_errs, _missing = inspect_chain_steps(chain.steps, self.model_manager)
        rep = validate_chain_spec(chain, self.model_manager, offline_mode=offline)
        missing_addons = self.missing_addons(_chain_dsp_specs(chain))
        missing_files = self.missing_step_files(_chain_dsp_specs(chain))
        addon_errors = [f"ADDON_NOT_INSTALLED: {a}" for a in missing_addons] + [f"FILE_NOT_FOUND: {f}" for f in missing_files]
        return {
            "valid": rep.valid and not missing_addons and not missing_files,
            "missing_addons": missing_addons,
            "errors": [*rep.errors, *addon_errors],
            "warnings": list(rep.warnings),
            "missing_model_ids": list(rep.missing_model_ids),
            "step_statuses": [
                {
                    "step_id": st.step_id,
                    "status": st.status,
                    "display_target": st.display_target,
                    "error": st.error,
                    "resolved_model_id": st.resolved_model_id,
                }
                for st in statuses
            ],
        }

    def list_chains(self) -> dict[str, Any]:
        builtins, users = self._load_all_chains()
        chains_out: list[dict[str, Any]] = []
        for chain in (*builtins, *users):
            d = chain.to_dict()
            d["builtin"] = chain.builtin
            d["validation"] = self._validation_dict(chain)
            chains_out.append(d)

        models_out: list[dict[str, Any]] = []
        for meta in sorted(self.model_manager.get_all_models(), key=lambda m: (not m.installed, m.name.lower())):
            spec = self.model_manager.get_model_spec(meta.id)
            stems = list(spec.stems) if spec is not None else list(meta.stems)
            derived = [d.name for d in spec.derived_outputs] if spec is not None else []
            models_out.append(
                {
                    "id": meta.id,
                    "name": meta.name,
                    "architecture": meta.architecture,
                    "installed": bool(meta.installed),
                    "stems": stems,
                    "derived": derived,
                }
            )
        return {
            "chains": chains_out,
            "available_models": models_out,
            "dsp_operations": list(DSP_OPERATIONS),
        }

    def validate_chain(self, spec_dict: dict[str, Any]) -> dict[str, Any]:
        try:
            chain = ChainSpec.from_dict(spec_dict, builtin=False)
        except ContractValidationError as exc:
            raise ControllerError("INVALID_CHAIN", str(exc)) from exc
        except Exception as exc:
            raise ControllerError("INVALID_CHAIN", str(exc)) from exc
        out = self._validation_dict(chain)
        out["chain"] = chain.to_dict()
        return out

    def save_chain(self, spec_dict: dict[str, Any]) -> dict[str, Any]:
        try:
            chain = ChainSpec.from_dict(spec_dict, builtin=False)
        except ContractValidationError as exc:
            raise ControllerError("INVALID_CHAIN", str(exc)) from exc
        except Exception as exc:
            raise ControllerError("INVALID_CHAIN", str(exc)) from exc

        builtins, users = self._load_all_chains()
        if any(b.id == chain.id for b in builtins):
            raise ControllerError("BUILTIN_READONLY", f"Cannot overwrite built-in preset {chain.id!r}")

        next_users = [c for c in users if c.id != chain.id]
        next_users.append(chain)
        with self._lock:
            self.settings.user_chains = [c.to_dict() for c in next_users]
            self.settings_manager.save()
        return self.list_chains()

    def delete_chain(self, chain_id: str) -> dict[str, Any]:
        cid = str(chain_id).strip()
        if not cid:
            raise ControllerError("INVALID_CHAIN", "chain_id must not be empty")
        builtins, users = self._load_all_chains()
        if any(b.id == cid for b in builtins):
            raise ControllerError("BUILTIN_READONLY", f"Cannot delete built-in preset {cid!r}")
        if not any(u.id == cid for u in users):
            raise ControllerError("CHAIN_NOT_FOUND", f"Custom chain preset not found: {cid!r}")
        next_users = [u for u in users if u.id != cid]
        with self._lock:
            self.settings.user_chains = [c.to_dict() for c in next_users]
            self.settings_manager.save()
        return self.list_chains()

    # ------------------------------------------------------------------
    # Chain Execution & Cancellation
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_inputs(paths: Iterable[str]) -> list[Path]:
        out: list[Path] = []
        seen: set[Path] = set()
        for raw in paths:
            s = str(raw).strip()
            if not s:
                continue
            p = Path(s)
            if p.is_dir():
                for found in scan_audio_files(str(p)):
                    fp = Path(found).resolve()
                    if fp not in seen:
                        seen.add(fp)
                        out.append(fp)
            elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    out.append(rp)
        return out

    def run_chain(
        self,
        chain_or_id: str | dict[str, Any],
        files: Sequence[str],
        *,
        output_dir: str | None = None,
        batch_by_stage: bool | None = None,
        keep_intermediate: bool | None = None,
    ) -> dict[str, Any]:
        if isinstance(chain_or_id, str):
            cid = chain_or_id.strip()
            builtins, users = self._load_all_chains()
            matched = next((c for c in (*builtins, *users) if c.id == cid), None)
            if matched is None:
                raise ControllerError("CHAIN_NOT_FOUND", f"Unknown chain preset: {cid!r}")
            chain = matched
        elif isinstance(chain_or_id, dict):  # pyright: ignore[reportUnnecessaryIsInstance]
            try:
                chain = ChainSpec.from_dict(chain_or_id, builtin=False)
            except ContractValidationError as exc:
                raise ControllerError("INVALID_CHAIN", str(exc)) from exc
            except Exception as exc:
                raise ControllerError("INVALID_CHAIN", str(exc)) from exc
        else:
            raise ControllerError("INVALID_CHAIN", "chain specification must be a preset id or ChainSpec dict")

        b_stage = bool(self.settings.lab_batch_by_stage) if batch_by_stage is None else bool(batch_by_stage)
        k_inter = bool(self.settings.lab_keep_intermediate) if keep_intermediate is None else bool(keep_intermediate)
        chain = dataclasses.replace(chain, batch_by_stage=b_stage, keep_intermediate=k_inter)

        resolved_inputs = self._collect_inputs(files)
        if not resolved_inputs:
            raise ControllerError("EMPTY_INPUTS", "No supported audio files selected for chain run")

        rep = validate_chain_spec(chain, self.model_manager, offline_mode=bool(self.settings.offline_mode))
        if not rep.valid:
            raise ControllerError("CHAIN_INVALID", "; ".join(rep.errors))
        self._require_addons(_chain_dsp_specs(chain))
        self._require_step_files(_chain_dsp_specs(chain))

        out_base = (output_dir or self.settings.output_folder or str(resolved_inputs[0].parent)).strip()
        target_out_dir = Path(out_base)

        with self._lock:
            if self._chain_running:
                raise ControllerError("CHAIN_RUNNING", "A chain execution is already in progress")
            cancel_ev = threading.Event()
            self._chain_running = True
            self._chain_cancel = cancel_ev
            self._chain_name = chain.name
            self._chain_error = ""
            self._chain_results = []
            self._chain_progress = {
                "step_index": 0,
                "total_steps": len(chain.steps),
                "step_id": chain.steps[0].step_id,
                "track_index": 0,
                "total_tracks": len(resolved_inputs),
                "message": "Starting chain...",
            }
            self._last_prog_emit = time.monotonic()
            snap = self.state()

        self._emit("lab", snap)

        def _on_progress(ev: ChainProgressEvent) -> None:
            now = time.monotonic()
            with self._lock:
                if cancel_ev.is_set() or self._closing:
                    return
                self._chain_progress = {
                    "step_index": ev.step_index,
                    "total_steps": ev.total_steps,
                    "step_id": ev.step_id,
                    "track_index": ev.track_index,
                    "total_tracks": ev.total_tracks,
                    "message": ev.message,
                }
                if (now - self._last_prog_emit) < 0.08:
                    return
                self._last_prog_emit = now
                p_snap = self.state()
            self._emit("lab", p_snap)

        def _worker() -> None:
            try:
                runner = self._chain_runner_factory(self.queue_manager, self.model_manager, self.settings)
                res = runner.run_chain(
                    chain,
                    resolved_inputs,
                    target_out_dir,
                    offline_mode=bool(self.settings.offline_mode),
                    cancel_event=cancel_ev,
                    on_progress=_on_progress,
                )
            except ChainExecutionError as exc:
                with self._lock:
                    if self._closing:
                        return
                    self._chain_running = False
                    self._chain_cancel = None
                    self._chain_progress = None
                    self._chain_error = "" if exc.code == "CANCELLED" else str(exc)
                    err_snap = self.state()
                self._emit("lab", err_snap)
                if exc.code != "CANCELLED":
                    self._emit("error", {"message": str(exc)})
                return
            except Exception as exc:
                with self._lock:
                    if self._closing:
                        return
                    self._chain_running = False
                    self._chain_cancel = None
                    self._chain_progress = None
                    self._chain_error = str(exc)
                    err_snap = self.state()
                self._emit("lab", err_snap)
                self._emit("error", {"message": str(exc)})
                return

            with self._lock:
                if self._closing:
                    return
                self._chain_running = False
                self._chain_cancel = None
                self._chain_progress = None
                self._chain_error = ""
                self._chain_results = list(res.track_results)
                done_snap = self.state()
            self._emit("lab", done_snap)

        threading.Thread(target=_worker, name="webui-lab-chain", daemon=True).start()
        return snap

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._analyze_cancel is not None:
                self._analyze_cancel.set()
            if self._chain_cancel is not None:
                self._chain_cancel.set()
            was_running = self._chain_running or self._analyzing
            if self._analyzing:
                self._analyzing = False
            self._chain_running = False
            self._chain_progress = None
            snap = self.state()
        if was_running:
            self.queue_manager.cancel_all()
        self._emit("lab", snap)
        return snap

    def open_result_in_mixer(self, track_index: int = -1) -> dict[str, Any]:
        with self._lock:
            if not self._chain_results:
                raise ControllerError("NO_CHAIN_RESULT", "No finished chain result available to open")
            try:
                tr = self._chain_results[track_index]
            except IndexError as exc:
                raise ControllerError("INVALID_INDEX", f"Invalid chain result index: {track_index}") from exc
            cname = self._chain_name or "Chain Result"
        req = build_session_from_chain_result(tr, chain_name=cname)
        return self.mixer_controller.open_session(req, default_save_dir=str(tr.final_output.parent))

    def close(self) -> None:
        with self._lock:
            self._closing = True
            if self._analyze_cancel is not None:
                self._analyze_cancel.set()
            if self._chain_cancel is not None:
                self._chain_cancel.set()
            was_running = self._chain_running
        if was_running:
            with contextlib.suppress(Exception):
                self.queue_manager.cancel_all()


def cast_dict(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ControllerError("INTERNAL", "Malformed mastering plan")
    return cast(dict[str, Any], value)


def cast_list(value: object) -> list[Any]:
    if not isinstance(value, list):
        raise ControllerError("INTERNAL", "Malformed mastering plan")
    return cast(list[Any], value)


def _chain_dsp_specs(chain: ChainSpec) -> list[DspStepSpec]:
    return [st.dsp for st in chain.steps if isinstance(st, DspStep)]


def level_match_factor(input_lufs: float, output_lufs: float) -> float:
    """Linear factor by which the processed file is louder than the source (1.0 when unknown).

    Fed to the mixer as ``attenuation_factor``: with level match on, a louder master is turned down
    by this factor so A/B compares tone and dynamics, not loudness.
    """
    if input_lufs <= -70.0 or output_lufs <= -70.0:
        return 1.0
    return round(min(8.0, max(0.125, 10.0 ** ((output_lufs - input_lufs) / 20.0))), 4)
