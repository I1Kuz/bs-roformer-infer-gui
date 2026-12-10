"""AI Audio Lab workspace: Track Analyzer, Quick CPU DSP, and Multi-Step Chain Builder."""

from __future__ import annotations

import contextlib
import queue
import re
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, cast, final

from app.audio.scanner import SUPPORTED_AUDIO_PATTERNS, scan_audio_files
from app.audio_engine.contracts import MixerSessionRequest, TrackSource
from app.audio_lab.contracts import DSP_OPERATIONS, AudioAnalysisReport, DspStepSpec
from app.audio_lab.runner import run_analyze_subprocess, run_dsp_subprocess
from app.core.i18n import get_translations
from app.core.logging import get_logger
from app.gui.styles import (
    COLOR_STATUS_SUCCESS,
    COLOR_STATUS_WARNING,
    COLOR_TEXT_MUTED,
)
from app.inference.chain_runner import (
    ChainProgressEvent,
    ChainRunner,
    ChainTrackResult,
    build_session_from_chain_result,
)
from app.inference.chains import (
    ChainSpec,
    ChainStep,
    DspStep,
    SeparateStep,
    load_builtin_chains,
    validate_chain_spec,
)
from app.inference.contracts import AudioExportFormat, ClippingPolicy, SampleRateMode
from app.inference.queue_manager import QueueManager
from app.models.download_queue import DownloadEvent, DownloadQueue
from app.models.manager import ModelManager
from app.storage.settings import AppSettings, SettingsManager

logger = get_logger(__name__)


def _format_step_summary(step: ChainStep) -> tuple[str, str, str]:
    """Returns (kind_label, target_label, detail_label) for Treeview rendering."""
    if isinstance(step, SeparateStep):
        return "AI", step.model_id, f"stem={step.stem_selector}"
    params_txt = ", ".join(f"{k}={v}" for k, v in step.dsp.params.items())
    return "DSP", step.dsp.operation, params_txt


@final
class _AddModelStepDialog(tk.Toplevel):
    """Modal picker for adding one AI Model separation step to the current chain."""

    def __init__(self, parent: tk.Misc, model_manager: ModelManager) -> None:
        super().__init__(parent)
        self.title("Add AI Model Step")
        self.transient(parent.winfo_toplevel())
        self.grab_set()
        self.resizable(False, False)
        self.result: tuple[str, str] | None = None

        self._models = sorted(model_manager.get_all_models(), key=lambda m: (not m.installed, m.name.lower()))
        self._model_manager = model_manager
        self._display_to_id: dict[str, str] = {}
        displays: list[str] = []
        for m in self._models:
            tag = "[Installed]" if m.installed else "[Not installed]"
            disp = f"{m.name} {tag} ({m.id})"
            self._display_to_id[disp] = m.id
            displays.append(disp)

        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)

        ttk.Label(body, text="Model:").grid(row=0, column=0, sticky="w", pady=4)
        self._model_var = tk.StringVar(value=displays[0] if displays else "")
        self._model_combo = ttk.Combobox(body, textvariable=self._model_var, values=displays, state="readonly", width=62)
        self._model_combo.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=4)
        _ = self._model_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_stems())

        ttk.Label(body, text="Output Stem:").grid(row=1, column=0, sticky="w", pady=4)
        self._stem_var = tk.StringVar(value="")
        self._stem_combo = ttk.Combobox(body, textvariable=self._stem_var, state="readonly", width=32)
        self._stem_combo.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=4)
        self._refresh_stems()

        btns = ttk.Frame(body)
        btns.grid(row=2, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="right", padx=(6, 0))
        ttk.Button(btns, text="Add", style="Primary.TButton", command=self._confirm).pack(side="right")

    def _refresh_stems(self) -> None:
        mid = self._display_to_id.get(self._model_var.get(), "")
        spec = self._model_manager.get_model_spec(mid) if mid else None
        stems: list[str] = []
        if spec is not None:
            stems = list(spec.stems) + [d.name for d in spec.derived_outputs]
        self._stem_combo["values"] = stems
        self._stem_var.set(stems[0] if stems else "")

    def _confirm(self) -> None:
        mid = self._display_to_id.get(self._model_var.get(), "")
        stem = self._stem_var.get().strip()
        if mid and stem:
            self.result = (mid, stem)
        self.destroy()


@final
class _AddDspStepDialog(tk.Toplevel):
    """Modal editor for adding a CPU DSP step with schema-valid defaults."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent)
        self.title("Add CPU DSP Step")
        self.transient(parent.winfo_toplevel())
        self.grab_set()
        self.resizable(False, False)
        self.result: DspStepSpec | None = None

        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)

        ttk.Label(body, text="Operation:").grid(row=0, column=0, sticky="w", pady=4)
        self._op_var = tk.StringVar(value="loudness_normalize")
        op_combo = ttk.Combobox(body, textvariable=self._op_var, values=list(DSP_OPERATIONS), state="readonly", width=24)
        op_combo.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=4)
        _ = op_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_op_changed())

        self._p1_lbl = ttk.Label(body, text="")
        self._p1_lbl.grid(row=1, column=0, sticky="w", pady=4)
        self._p1_var = tk.StringVar(value="-14.0")
        ttk.Entry(body, textvariable=self._p1_var, width=16).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=4)

        self._p2_lbl = ttk.Label(body, text="")
        self._p2_lbl.grid(row=2, column=0, sticky="w", pady=4)
        self._p2_var = tk.StringVar(value="-1.0")
        self._p2_entry = ttk.Entry(body, textvariable=self._p2_var, width=16)
        self._p2_entry.grid(row=2, column=1, sticky="w", padx=(8, 0), pady=4)

        self._on_op_changed()

        btns = ttk.Frame(body)
        btns.grid(row=3, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="right", padx=(6, 0))
        ttk.Button(btns, text="Add", style="Primary.TButton", command=self._confirm).pack(side="right")

    def _on_op_changed(self) -> None:
        op = self._op_var.get()
        if op == "trim_silence":
            _ = self._p1_lbl.config(text="Threshold (dBFS):")
            self._p1_var.set("-50.0")
            _ = self._p2_lbl.config(text="Pad (ms):")
            self._p2_var.set("50.0")
        elif op == "loudness_normalize":
            _ = self._p1_lbl.config(text="Target LUFS:")
            self._p1_var.set("-14.0")
            _ = self._p2_lbl.config(text="True Peak Ceiling:")
            self._p2_var.set("-1.0")
        elif op == "highpass":
            _ = self._p1_lbl.config(text="Cutoff (Hz):")
            self._p1_var.set("80.0")
            _ = self._p2_lbl.config(text="Remove DC (1/0):")
            self._p2_var.set("1")
        else:
            _ = self._p1_lbl.config(text="Threshold (dBFS):")
            self._p1_var.set("-45.0")
            _ = self._p2_lbl.config(text="Range (dB):")
            self._p2_var.set("-24.0")

    def _confirm(self) -> None:
        try:
            op = self._op_var.get()
            v1 = float(self._p1_var.get().strip())
            v2 = float(self._p2_var.get().strip())
            if op == "trim_silence":
                params: dict[str, int | float | bool | str] = {
                    "threshold_db": v1,
                    "pad_ms": v2,
                    "fade_ms": 15.0,
                    "mode": "both",
                }
            elif op == "loudness_normalize":
                params = {"target_lufs": v1, "true_peak_ceiling_dbtp": v2}
            elif op == "highpass":
                params = {"cutoff_hz": v1, "remove_dc": bool(int(v2))}
            elif op == "noise_gate":
                params = {"threshold_db": v1, "range_db": v2, "attack_ms": 5.0, "release_ms": 80.0}
            else:
                return
            self.result = DspStepSpec(operation=op, params=params)  # type: ignore[arg-type]
        except Exception as exc:
            _ = messagebox.showerror("Invalid DSP Parameters", str(exc), parent=self)
            return
        self.destroy()


@final
class AudioLabPanel(ttk.Frame):
    """Combined Track Analyzer, Quick DSP, and Multi-Step Chain workspace."""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        settings_manager: SettingsManager,
        model_manager: ModelManager,
        queue_manager: QueueManager,
        on_open_session: Callable[[MixerSessionRequest, str | None], None],
    ) -> None:
        super().__init__(parent)
        self.settings_manager: SettingsManager = settings_manager
        self.settings: AppSettings = settings_manager.settings
        self.model_manager: ModelManager = model_manager
        self.queue_manager: QueueManager = queue_manager
        self.on_open_session: Callable[[MixerSessionRequest, str | None], None] = on_open_session

        self._closing: bool = False
        self._analyzing: bool = False
        self._dsp_running: bool = False
        self._chain_running: bool = False
        self._chain_cancel: threading.Event | None = None
        self._last_report: AudioAnalysisReport | None = None
        self._last_track_result: ChainTrackResult | None = None
        self._last_chain_name: str = ""

        self._builtin_chains: list[ChainSpec] = load_builtin_chains()
        self._user_chains: list[ChainSpec] = self._load_user_chains()
        self._current_chain_steps: list[ChainStep] = []
        self._missing_model_ids: tuple[str, ...] = ()
        self._ui_queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._ui_poll_after_id: str | None = None

        self._download_queue: DownloadQueue = DownloadQueue(model_manager, self._on_download_event)
        self._build_ui()
        self._populate_presets()
        self.refresh_translations()
        self._schedule_ui_poll()

    def _load_user_chains(self) -> list[ChainSpec]:
        out: list[ChainSpec] = []
        for item in self.settings.user_chains:
            with contextlib.suppress(Exception):
                out.append(ChainSpec.from_dict(item, builtin=False))
        return out

    def _dispatch(self, fn: Callable[[], None]) -> None:
        if self._closing:
            return
        self._ui_queue.put(fn)

    def _schedule_ui_poll(self) -> None:
        if self._closing:
            return
        with contextlib.suppress(tk.TclError, RuntimeError):
            self._ui_poll_after_id = self.after(40, self._poll_ui_callbacks)

    def _poll_ui_callbacks(self) -> None:
        self._ui_poll_after_id = None
        if self._closing:
            return
        while True:
            try:
                fn = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            if self._closing:
                return
            fn()
        self._schedule_ui_poll()

    def _build_ui(self) -> None:
        t = get_translations().lab

        # ------------------------------------------------------------------
        # 1. Track Analyzer & Quick CPU DSP
        # ------------------------------------------------------------------
        self.analyzer_frame = ttk.LabelFrame(self, text=t.analyzer_frame, padding=10)
        self.analyzer_frame.pack(fill="x", pady=(0, 10))

        row_file = ttk.Frame(self.analyzer_frame)
        row_file.pack(fill="x")
        self.lbl_track = ttk.Label(row_file, text=t.track_lbl)
        self.lbl_track.pack(side="left")
        self.file_var = tk.StringVar(value="")
        ttk.Entry(row_file, textvariable=self.file_var).pack(side="left", fill="x", expand=True, padx=6)
        self.btn_browse_file = ttk.Button(row_file, text=t.browse, style="Compact.TButton", command=self._browse_file)
        self.btn_browse_file.pack(side="left", padx=(0, 6))
        self.btn_analyze = ttk.Button(
            row_file, text=t.btn_analyze, style="Primary.TButton", command=self._start_analyze
        )
        self.btn_analyze.pack(side="left")

        self.metrics_var = tk.StringVar(value=t.no_analysis)
        ttk.Label(self.analyzer_frame, textvariable=self.metrics_var, font=("TkDefaultFont", 9, "bold")).pack(
            anchor="w", pady=(8, 2)
        )
        self.warnings_var = tk.StringVar(value="")
        self.warnings_lbl = ttk.Label(
            self.analyzer_frame, textvariable=self.warnings_var, foreground=COLOR_STATUS_WARNING
        )
        self.warnings_lbl.pack(anchor="w")

        # Quick DSP Strip
        self.dsp_frame = ttk.LabelFrame(self.analyzer_frame, text=t.dsp_frame, padding=8)
        self.dsp_frame.pack(fill="x", pady=(8, 0))

        self.chk_trim_var = tk.BooleanVar(value=False)
        self.chk_trim = ttk.Checkbutton(self.dsp_frame, text=t.chk_trim, variable=self.chk_trim_var)
        self.chk_trim.pack(side="left", padx=(0, 10))

        self.chk_norm_var = tk.BooleanVar(value=True)
        self.chk_norm = ttk.Checkbutton(self.dsp_frame, text=t.chk_norm, variable=self.chk_norm_var)
        self.chk_norm.pack(side="left")
        self.norm_lufs_var = tk.StringVar(value="-14.0")
        ttk.Entry(self.dsp_frame, textvariable=self.norm_lufs_var, width=6).pack(side="left", padx=(2, 10))

        self.chk_hp_var = tk.BooleanVar(value=False)
        self.chk_hp = ttk.Checkbutton(self.dsp_frame, text=t.chk_hp, variable=self.chk_hp_var)
        self.chk_hp.pack(side="left")
        self.hp_hz_var = tk.StringVar(value="80")
        ttk.Entry(self.dsp_frame, textvariable=self.hp_hz_var, width=5).pack(side="left", padx=(2, 10))

        self.chk_gate_var = tk.BooleanVar(value=False)
        self.chk_gate = ttk.Checkbutton(self.dsp_frame, text=t.chk_gate, variable=self.chk_gate_var)
        self.chk_gate.pack(side="left")
        self.gate_db_var = tk.StringVar(value="-45")
        ttk.Entry(self.dsp_frame, textvariable=self.gate_db_var, width=5).pack(side="left", padx=(2, 10))

        self.btn_apply_dsp = ttk.Button(
            self.dsp_frame, text=t.btn_apply_dsp, style="Action.TButton", command=self._start_quick_dsp
        )
        self.btn_apply_dsp.pack(side="right")

        # ------------------------------------------------------------------
        # 2. Multi-Step AI + DSP Chain Builder
        # ------------------------------------------------------------------
        self.chains_frame = ttk.LabelFrame(self, text=t.chains_frame, padding=10)
        self.chains_frame.pack(fill="both", expand=True)

        preset_bar = ttk.Frame(self.chains_frame)
        preset_bar.pack(fill="x", pady=(0, 6))
        self.lbl_preset = ttk.Label(preset_bar, text=t.preset_lbl)
        self.lbl_preset.pack(side="left")
        self.preset_var = tk.StringVar(value="")
        self.preset_combo = ttk.Combobox(preset_bar, textvariable=self.preset_var, state="readonly", width=36)
        self.preset_combo.pack(side="left", padx=6)
        _ = self.preset_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_preset_selected())
        self.btn_save_preset = ttk.Button(
            preset_bar, text=t.btn_save_preset, style="Compact.TButton", command=self._save_user_preset
        )
        self.btn_save_preset.pack(side="left", padx=(0, 4))
        self.btn_delete_preset = ttk.Button(
            preset_bar, text=t.btn_delete_preset, style="Compact.TButton", command=self._delete_user_preset
        )
        self.btn_delete_preset.pack(side="left")

        self.preset_desc_var = tk.StringVar(value="")
        ttk.Label(preset_bar, textvariable=self.preset_desc_var, foreground=COLOR_TEXT_MUTED).pack(
            side="left", padx=(12, 0), fill="x", expand=True
        )

        # Steps Table
        tree_wrap = ttk.Frame(self.chains_frame)
        tree_wrap.pack(fill="both", expand=True, pady=(0, 6))
        cols = ("step", "kind", "target", "params", "status")
        self.steps_tree = ttk.Treeview(tree_wrap, columns=cols, show="headings", height=6, selectmode="browse")
        _ = self.steps_tree.column("step", width=55, anchor="center", stretch=False)
        _ = self.steps_tree.column("kind", width=55, anchor="center", stretch=False)
        _ = self.steps_tree.column("target", width=280, anchor="w")
        _ = self.steps_tree.column("params", width=180, anchor="w")
        _ = self.steps_tree.column("status", width=110, anchor="center", stretch=False)
        yview_fn: Any = cast(Any, self.steps_tree).yview
        scroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=lambda *a: yview_fn(*a))
        _ = self.steps_tree.configure(yscrollcommand=scroll.set)
        self.steps_tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        # Step Builder Toolbar
        step_bar = ttk.Frame(self.chains_frame)
        step_bar.pack(fill="x", pady=(0, 6))
        self.btn_add_model = ttk.Button(
            step_bar, text=t.btn_add_model, style="Compact.TButton", command=self._add_model_step
        )
        self.btn_add_model.pack(side="left", padx=(0, 4))
        self.btn_add_dsp = ttk.Button(
            step_bar, text=t.btn_add_dsp, style="Compact.TButton", command=self._add_dsp_step
        )
        self.btn_add_dsp.pack(side="left", padx=(0, 8))
        self.btn_move_up = ttk.Button(
            step_bar, text=t.btn_move_up, width=3, style="Compact.TButton", command=lambda: self._move_step(-1)
        )
        self.btn_move_up.pack(side="left", padx=(0, 2))
        self.btn_move_down = ttk.Button(
            step_bar, text=t.btn_move_down, width=3, style="Compact.TButton", command=lambda: self._move_step(1)
        )
        self.btn_move_down.pack(side="left", padx=(0, 4))
        self.btn_remove_step = ttk.Button(
            step_bar, text=t.btn_remove_step, style="Compact.TButton", command=self._remove_step
        )
        self.btn_remove_step.pack(side="left")

        self.dep_status_var = tk.StringVar(value="")
        self.dep_status_lbl = ttk.Label(step_bar, textvariable=self.dep_status_var)
        self.dep_status_lbl.pack(side="left", padx=(12, 6))
        self.btn_download_missing = ttk.Button(
            step_bar, text=t.btn_download_missing, style="Action.TButton", command=self._download_missing_models
        )

        # Execution Options & Output Folder
        opts_bar = ttk.Frame(self.chains_frame)
        opts_bar.pack(fill="x", pady=(0, 6))
        self.batch_stage_var = tk.BooleanVar(value=bool(self.settings.lab_batch_by_stage))
        self.chk_stage_by_stage = ttk.Checkbutton(
            opts_bar, text=t.chk_stage_by_stage, variable=self.batch_stage_var, command=self._save_lab_toggles
        )
        self.chk_stage_by_stage.pack(side="left", padx=(0, 14))

        self.keep_inter_var = tk.BooleanVar(value=bool(self.settings.lab_keep_intermediate))
        self.chk_keep_intermediate = ttk.Checkbutton(
            opts_bar, text=t.chk_keep_intermediate, variable=self.keep_inter_var, command=self._save_lab_toggles
        )
        self.chk_keep_intermediate.pack(side="left", padx=(0, 14))

        self.lbl_out_dir = ttk.Label(opts_bar, text=t.out_dir_lbl)
        self.lbl_out_dir.pack(side="left")
        self.chain_out_var = tk.StringVar(value=self.settings.output_folder or "")
        ttk.Entry(opts_bar, textvariable=self.chain_out_var).pack(side="left", fill="x", expand=True, padx=6)
        self.btn_browse_out = ttk.Button(
            opts_bar, text=t.browse, style="Compact.TButton", command=self._browse_out_dir
        )
        self.btn_browse_out.pack(side="left")

        # Run Footer
        run_bar = ttk.Frame(self.chains_frame)
        run_bar.pack(fill="x")
        self.btn_run_file = ttk.Button(
            run_bar, text=t.btn_run_file, style="Primary.TButton", command=self._run_chain_on_file
        )
        self.btn_run_file.pack(side="left", padx=(0, 6))
        self.btn_run_folder = ttk.Button(
            run_bar, text=t.btn_run_folder, style="Action.TButton", command=self._run_chain_on_folder
        )
        self.btn_run_folder.pack(side="left", padx=(0, 6))
        self.btn_cancel_chain = ttk.Button(
            run_bar, text=t.btn_cancel_chain, style="Compact.TButton", command=self._cancel_chain, state="disabled"
        )
        self.btn_cancel_chain.pack(side="left", padx=(0, 10))

        self.chain_status_var = tk.StringVar(value="")
        ttk.Label(run_bar, textvariable=self.chain_status_var, foreground=COLOR_TEXT_MUTED).pack(
            side="left", fill="x", expand=True
        )
        self.btn_open_result_mixer = ttk.Button(
            run_bar,
            text=t.btn_open_result_mixer,
            style="Action.TButton",
            command=self._open_last_chain_in_mixer,
            state="disabled",
        )
        self.btn_open_result_mixer.pack(side="right")

    def refresh_translations(self) -> None:
        t = get_translations().lab
        _ = self.analyzer_frame.config(text=t.analyzer_frame)
        _ = self.lbl_track.config(text=t.track_lbl)
        _ = self.btn_browse_file.config(text=t.browse)
        _ = self.btn_analyze.config(text=t.analyzing if self._analyzing else t.btn_analyze)
        _ = self.dsp_frame.config(text=t.dsp_frame)
        _ = self.chk_trim.config(text=t.chk_trim)
        _ = self.chk_norm.config(text=t.chk_norm)
        _ = self.chk_hp.config(text=t.chk_hp)
        _ = self.chk_gate.config(text=t.chk_gate)
        _ = self.btn_apply_dsp.config(text=t.dsp_running if self._dsp_running else t.btn_apply_dsp)
        _ = self.chains_frame.config(text=t.chains_frame)
        _ = self.lbl_preset.config(text=t.preset_lbl)
        _ = self.btn_save_preset.config(text=t.btn_save_preset)
        _ = self.btn_delete_preset.config(text=t.btn_delete_preset)
        _ = self.btn_add_model.config(text=t.btn_add_model)
        _ = self.btn_add_dsp.config(text=t.btn_add_dsp)
        _ = self.btn_remove_step.config(text=t.btn_remove_step)
        _ = self.btn_download_missing.config(text=t.btn_download_missing)
        _ = self.chk_stage_by_stage.config(text=t.chk_stage_by_stage)
        _ = self.chk_keep_intermediate.config(text=t.chk_keep_intermediate)
        _ = self.lbl_out_dir.config(text=t.out_dir_lbl)
        _ = self.btn_browse_out.config(text=t.browse)
        _ = self.btn_run_file.config(text=t.btn_run_file)
        _ = self.btn_run_folder.config(text=t.btn_run_folder)
        _ = self.btn_cancel_chain.config(text=t.btn_cancel_chain)
        _ = self.btn_open_result_mixer.config(text=t.btn_open_result_mixer)

        _ = self.steps_tree.heading("step", text=t.col_step)
        _ = self.steps_tree.heading("kind", text=t.col_kind)
        _ = self.steps_tree.heading("target", text=t.col_target)
        _ = self.steps_tree.heading("params", text=t.col_stem_or_params)
        _ = self.steps_tree.heading("status", text=t.col_status)

        if self._last_report is not None:
            self._render_report(self._last_report)
        elif not self._analyzing:
            self.metrics_var.set(t.no_analysis)
        self._refresh_steps_tree()

    def _save_lab_toggles(self) -> None:
        self.settings.lab_batch_by_stage = bool(self.batch_stage_var.get())
        self.settings.lab_keep_intermediate = bool(self.keep_inter_var.get())
        self.settings_manager.save()

    # ------------------------------------------------------------------
    # Analyzer & Quick DSP
    # ------------------------------------------------------------------
    def _browse_file(self) -> None:
        chosen = filedialog.askopenfilename(
            title=get_translations().lab.track_lbl,
            filetypes=[
                (get_translations().queue.file_filter_audio, SUPPORTED_AUDIO_PATTERNS),
                ("All Files", "*.*"),
            ],
        )
        if chosen:
            self.file_var.set(chosen)
            self._start_analyze()

    def load_and_analyze_file(self, path: Path) -> None:
        """Called from QueuePanel 'Analyze in Audio Lab' or external triggers."""
        self.file_var.set(str(path))
        self._start_analyze()

    def _start_analyze(self) -> None:
        t = get_translations().lab
        raw = self.file_var.get().strip()
        if not raw or self._analyzing:
            return
        file_path = Path(raw)
        if not file_path.is_file():
            _ = messagebox.showerror(t.err_title, f"File not found:\n{file_path}", parent=self)
            return

        self._analyzing = True
        _ = self.btn_analyze.config(text=t.analyzing, state="disabled")

        def _worker() -> None:
            try:
                report = run_analyze_subprocess(file_path)
            except Exception as exc:
                self._dispatch(lambda e=exc: self._on_analyze_done(None, e))
                return
            self._dispatch(lambda r=report: self._on_analyze_done(r, None))

        threading.Thread(target=_worker, daemon=True, name="lab-analyze").start()

    def _on_analyze_done(self, report: AudioAnalysisReport | None, err: Exception | None) -> None:
        self._analyzing = False
        t = get_translations().lab
        _ = self.btn_analyze.config(text=t.btn_analyze, state="normal")
        if err is not None or report is None:
            _ = messagebox.showerror(t.err_title, str(err or "Analysis failed"), parent=self)
            return
        self._last_report = report
        self._render_report(report)

    def _render_report(self, report: AudioAnalysisReport) -> None:
        t = get_translations().lab
        bpm_q = "?" if report.bpm_confidence < 0.25 else ""
        self.metrics_var.set(
            t.metrics_fmt.format(
                lufs=report.integrated_lufs,
                lra=report.lra_lu,
                tp=report.true_peak_dbtp,
                bpm=report.bpm,
                bpm_q=bpm_q,
                key=report.musical_key,
                camelot=report.camelot_key,
                lead=report.leading_silence_sec,
                trail=report.trailing_silence_sec,
            )
        )
        warns: list[str] = []
        if report.clipped_samples > 0 or report.true_peak_dbtp > -0.1:
            warns.append(t.warn_clipping_fmt.format(count=report.clipped_samples))
        if abs(report.dc_offset) >= 0.005:
            warns.append(t.warn_dc)
        if report.leading_silence_sec >= 0.4 or report.trailing_silence_sec >= 0.4:
            warns.append(t.warn_silence)
        self.warnings_var.set("  |  ".join(warns))
        _ = self.warnings_lbl.config(foreground=COLOR_STATUS_WARNING if warns else COLOR_STATUS_SUCCESS)

    def _build_quick_dsp_steps(self) -> list[DspStepSpec]:
        steps: list[DspStepSpec] = []
        if self.chk_trim_var.get():
            steps.append(DspStepSpec("trim_silence", {"threshold_db": -50.0, "pad_ms": 50.0, "fade_ms": 15.0}))
        if self.chk_hp_var.get():
            hz = float(self.hp_hz_var.get().strip())
            steps.append(DspStepSpec("highpass", {"cutoff_hz": hz, "remove_dc": True}))
        if self.chk_gate_var.get():
            db = float(self.gate_db_var.get().strip())
            steps.append(DspStepSpec("noise_gate", {"threshold_db": db, "range_db": -24.0}))
        if self.chk_norm_var.get():
            target = float(self.norm_lufs_var.get().strip())
            steps.append(DspStepSpec("loudness_normalize", {"target_lufs": target, "true_peak_ceiling_dbtp": -1.0}))
        return steps

    def _start_quick_dsp(self) -> None:
        t = get_translations().lab
        raw = self.file_var.get().strip()
        if not raw or self._dsp_running:
            return
        in_path = Path(raw)
        if not in_path.is_file():
            _ = messagebox.showerror(t.err_title, f"File not found:\n{in_path}", parent=self)
            return
        try:
            steps = self._build_quick_dsp_steps()
        except Exception as exc:
            _ = messagebox.showerror(t.err_title, str(exc), parent=self)
            return
        if not steps:
            return

        out_base = Path(self.chain_out_var.get().strip() or str(in_path.parent))
        out_path = out_base / f"{in_path.stem}__dsp.wav"
        self._dsp_running = True
        _ = self.btn_apply_dsp.config(text=t.dsp_running, state="disabled")

        def _worker() -> None:
            try:
                res = run_dsp_subprocess(in_path, steps, out_path, export_format=AudioExportFormat.WAV_24)
            except Exception as exc:
                self._dispatch(lambda e=exc: self._on_quick_dsp_done(in_path, None, e))
                return
            self._dispatch(lambda r=res.output_path: self._on_quick_dsp_done(in_path, r, None))

        threading.Thread(target=_worker, daemon=True, name="lab-quick-dsp").start()

    def _on_quick_dsp_done(self, orig: Path, processed: Path | None, err: Exception | None) -> None:
        self._dsp_running = False
        t = get_translations().lab
        _ = self.btn_apply_dsp.config(text=t.btn_apply_dsp, state="normal")
        if err is not None or processed is None:
            _ = messagebox.showerror(t.err_title, str(err or "DSP failed"), parent=self)
            return

        req = MixerSessionRequest(
            title=orig.stem,
            model_name="Quick DSP",
            tracks=(
                TrackSource(track_id="original", label=f"Original ({orig.name})", kind="original", path=str(orig)),
                TrackSource(track_id="dsp", label=f"DSP ({processed.name})", kind="stem", path=str(processed)),
            ),
            attenuation_factor=1.0,
        )
        self.on_open_session(req, str(processed.parent))

    # ------------------------------------------------------------------
    # Multi-Step Chain Builder & Dependency Resolution
    # ------------------------------------------------------------------
    def _all_presets(self) -> list[ChainSpec]:
        return [*self._builtin_chains, *self._user_chains]

    def _populate_presets(self, select_id: str | None = None) -> None:
        presets = self._all_presets()
        names = [p.name if p.builtin else f"{p.name} (Custom)" for p in presets]
        self.preset_combo["values"] = names
        if not presets:
            return
        idx = 0
        if select_id is not None:
            for i, p in enumerate(presets):
                if p.id == select_id:
                    idx = i
                    break
        self.preset_var.set(names[idx])
        self._load_chain_into_builder(presets[idx])

    def _selected_preset(self) -> ChainSpec | None:
        presets = self._all_presets()
        idx = self.preset_combo.current()
        if 0 <= idx < len(presets):
            return presets[idx]
        return None

    def _on_preset_selected(self) -> None:
        p = self._selected_preset()
        if p is not None:
            self._load_chain_into_builder(p)

    def _load_chain_into_builder(self, chain: ChainSpec) -> None:
        self._current_chain_steps = list(chain.steps)
        self.preset_desc_var.set(chain.description)
        _ = self.btn_delete_preset.config(state="disabled" if chain.builtin else "normal")
        self._refresh_steps_tree()

    def _build_current_chain_spec(self, *, custom_id: str | None = None, custom_name: str | None = None) -> ChainSpec:
        preset = self._selected_preset()
        cid = custom_id or (preset.id if preset is not None else "custom_chain")
        cname = custom_name or (preset.name if preset is not None else "Custom Chain")
        fmt = AudioExportFormat.WAV_24
        with contextlib.suppress(ValueError):
            fmt = AudioExportFormat(self.settings.export_format)
        return ChainSpec(
            id=cid,
            name=cname,
            description=preset.description if preset is not None else "Custom user chain",
            steps=tuple(self._current_chain_steps),
            keep_intermediate=bool(self.keep_inter_var.get()),
            batch_by_stage=bool(self.batch_stage_var.get()),
            export_format=fmt,
            clipping_policy=ClippingPolicy.LINEAR_ATTENUATE,
            sample_rate_mode=SampleRateMode.SOURCE,
            builtin=False,
        )

    def _refresh_steps_tree(self) -> None:
        t = get_translations().lab
        for iid in self.steps_tree.get_children():
            self.steps_tree.delete(iid)

        missing: list[str] = []
        for idx, step in enumerate(self._current_chain_steps):
            kind_lbl, target_lbl, params_lbl = _format_step_summary(step)
            status_lbl = t.status_ready
            if isinstance(step, SeparateStep):
                spec = self.model_manager.get_model_spec(step.model_id)
                if spec is None:
                    status_lbl = t.status_invalid
                else:
                    target_lbl = spec.name
                    avail = set(spec.stems) | {d.name for d in spec.derived_outputs}
                    if step.stem_selector not in avail:
                        status_lbl = t.status_invalid
                    else:
                        meta = self.model_manager.get_model(spec.id)
                        if meta is None or not meta.installed:
                            status_lbl = t.status_missing
                            if spec.id not in missing:
                                missing.append(spec.id)
            _ = self.steps_tree.insert(
                "", "end", values=(f"{idx + 1}", kind_lbl, target_lbl, params_lbl, status_lbl)
            )

        self._missing_model_ids = tuple(missing)
        if missing:
            self.dep_status_var.set(f"{len(missing)} missing model(s)")
            _ = self.dep_status_lbl.config(foreground=COLOR_STATUS_WARNING)
            self.btn_download_missing.pack(side="right")
        else:
            self.dep_status_var.set("All chain dependencies ready" if self._current_chain_steps else "")
            _ = self.dep_status_lbl.config(foreground=COLOR_STATUS_SUCCESS)
            self.btn_download_missing.pack_forget()

    def _next_step_id(self, prefix: str) -> str:
        existing = {s.step_id for s in self._current_chain_steps}
        idx = len(self._current_chain_steps) + 1
        while f"{prefix}_{idx}" in existing:
            idx += 1
        return f"{prefix}_{idx}"

    def _add_model_step(self) -> None:
        dlg = _AddModelStepDialog(self, self.model_manager)
        self.wait_window(dlg)
        if dlg.result is None:
            return
        mid, stem = dlg.result
        self._current_chain_steps.append(SeparateStep(step_id=self._next_step_id("sep"), model_id=mid, stem_selector=stem))
        self._refresh_steps_tree()

    def _add_dsp_step(self) -> None:
        dlg = _AddDspStepDialog(self)
        self.wait_window(dlg)
        if dlg.result is None:
            return
        self._current_chain_steps.append(DspStep(step_id=self._next_step_id("dsp"), dsp=dlg.result))
        self._refresh_steps_tree()

    def _selected_step_index(self) -> int | None:
        sel = self.steps_tree.selection()
        if not sel:
            return None
        return self.steps_tree.index(sel[0])

    def _move_step(self, delta: int) -> None:
        idx = self._selected_step_index()
        if idx is None:
            return
        nxt = idx + delta
        if not (0 <= nxt < len(self._current_chain_steps)):
            return
        steps = self._current_chain_steps
        steps[idx], steps[nxt] = steps[nxt], steps[idx]
        self._refresh_steps_tree()
        children = self.steps_tree.get_children()
        if 0 <= nxt < len(children):
            self.steps_tree.selection_set(children[nxt])

    def _remove_step(self) -> None:
        idx = self._selected_step_index()
        if idx is None:
            return
        del self._current_chain_steps[idx]
        self._refresh_steps_tree()

    def _save_user_preset(self) -> None:
        t = get_translations().lab
        if not self._current_chain_steps:
            _ = messagebox.showwarning(t.err_title, "Add at least one step before saving.", parent=self)
            return
        name = simpledialog.askstring(t.save_preset_title, t.save_preset_prompt, parent=self)
        if not name or not name.strip():
            return
        clean_name = name.strip()
        slug = re.sub(r"[^a-z0-9_]+", "_", clean_name.lower()).strip("_") or "custom"
        cid = f"user_{slug}"
        try:
            spec = self._build_current_chain_spec(custom_id=cid, custom_name=clean_name)
        except Exception as exc:
            _ = messagebox.showerror(t.err_title, str(exc), parent=self)
            return
        self._user_chains = [c for c in self._user_chains if c.id != cid]
        self._user_chains.append(spec)
        self.settings.user_chains = [c.to_dict() for c in self._user_chains]
        self.settings_manager.save()
        self._populate_presets(select_id=cid)

    def _delete_user_preset(self) -> None:
        sel = self._selected_preset()
        if sel is None or sel.builtin:
            return
        self._user_chains = [c for c in self._user_chains if c.id != sel.id]
        self.settings.user_chains = [c.to_dict() for c in self._user_chains]
        self.settings_manager.save()
        self._populate_presets()

    # ------------------------------------------------------------------
    # Missing-Model Download Integration
    # ------------------------------------------------------------------
    def _download_missing_models(self) -> None:
        if not self._missing_model_ids:
            return
        _ = self._download_queue.enqueue(self._missing_model_ids)
        _ = self.btn_download_missing.config(state="disabled")

    def _on_download_event(self, ev: DownloadEvent) -> None:
        def _apply() -> None:
            t = get_translations().lab
            if ev.kind == "progress":
                self.dep_status_var.set(t.downloading_fmt.format(model_id=ev.model_id, pct=ev.fraction * 100.0))
            elif ev.kind == "done":
                self.model_manager.refresh_installed_status(verify_sha256=False)
                self._refresh_steps_tree()
                if ev.outcome == "error" and ev.error:
                    self.dep_status_var.set(ev.error)
            elif ev.kind == "idle":
                _ = self.btn_download_missing.config(state="normal")
                self._refresh_steps_tree()

        self._dispatch(_apply)

    # ------------------------------------------------------------------
    # Chain Execution
    # ------------------------------------------------------------------
    def _browse_out_dir(self) -> None:
        chosen = filedialog.askdirectory(title=get_translations().lab.out_dir_lbl)
        if chosen:
            self.chain_out_var.set(chosen)

    def _run_chain_on_file(self) -> None:
        t = get_translations().lab
        raw = self.file_var.get().strip()
        if not raw:
            self._browse_file()
            raw = self.file_var.get().strip()
        if not raw:
            return
        in_path = Path(raw)
        if not in_path.is_file():
            _ = messagebox.showerror(t.err_title, f"File not found:\n{in_path}", parent=self)
            return
        out_dir = Path(self.chain_out_var.get().strip() or str(in_path.parent))
        self._start_chain([in_path], out_dir)

    def _run_chain_on_folder(self) -> None:
        t = get_translations().lab
        folder = filedialog.askdirectory(title=t.btn_run_folder)
        if not folder:
            return
        files = [Path(p) for p in scan_audio_files(folder)]
        if not files:
            _ = messagebox.showinfo(t.err_title, "No supported audio files found in folder.", parent=self)
            return
        out_dir = Path(self.chain_out_var.get().strip() or folder)
        self._start_chain(files, out_dir)

    def _start_chain(self, files: list[Path], output_dir: Path) -> None:
        t = get_translations().lab
        if self._chain_running:
            return
        try:
            chain = self._build_current_chain_spec()
        except Exception as exc:
            _ = messagebox.showerror(t.err_title, str(exc), parent=self)
            return

        rep = validate_chain_spec(chain, self.model_manager, offline_mode=bool(self.settings.offline_mode))
        if not rep.valid:
            _ = messagebox.showerror(t.err_title, "\n".join(rep.errors), parent=self)
            return
        if rep.missing_model_ids and self.settings.offline_mode:
            _ = messagebox.showerror(t.err_title, "\n".join(rep.warnings), parent=self)
            return

        self._chain_running = True
        self._chain_cancel = threading.Event()
        cancel_ev = self._chain_cancel
        _ = self.btn_run_file.config(state="disabled")
        _ = self.btn_run_folder.config(state="disabled")
        _ = self.btn_cancel_chain.config(state="normal")
        self.chain_status_var.set("Starting chain...")

        runner = ChainRunner(
            queue_manager=self.queue_manager,
            model_manager=self.model_manager,
            settings=self.settings,
        )

        def _on_prog(ev: ChainProgressEvent) -> None:
            self._dispatch(lambda e=ev: self.chain_status_var.set(f"[{e.step_index + 1}/{e.total_steps}] {e.message}"))

        def _worker() -> None:
            try:
                res = runner.run_chain(chain, files, output_dir, cancel_event=cancel_ev, on_progress=_on_prog)
            except Exception as exc:
                self._dispatch(lambda e=exc: self._on_chain_done(chain.name, output_dir, None, e))
                return
            self._dispatch(lambda r=res: self._on_chain_done(chain.name, output_dir, r.track_results, None))

        threading.Thread(target=_worker, daemon=True, name="lab-chain-runner").start()

    def _cancel_chain(self) -> None:
        if self._chain_cancel is not None:
            self._chain_cancel.set()
        self.queue_manager.cancel_all()

    def _on_chain_done(
        self,
        chain_name: str,
        out_dir: Path,
        results: tuple[ChainTrackResult, ...] | None,
        err: Exception | None,
    ) -> None:
        self._chain_running = False
        self._chain_cancel = None
        t = get_translations().lab
        _ = self.btn_run_file.config(state="normal")
        _ = self.btn_run_folder.config(state="normal")
        _ = self.btn_cancel_chain.config(state="disabled")

        if err is not None or not results:
            self.chain_status_var.set(str(err or "Chain failed"))
            if err is not None:
                _ = messagebox.showerror(t.err_title, str(err), parent=self)
            return

        self._last_track_result = results[-1]
        self._last_chain_name = chain_name
        self.chain_status_var.set(t.chain_done_fmt.format(count=len(results), out_dir=out_dir))
        _ = self.btn_open_result_mixer.config(state="normal")
        self._refresh_steps_tree()

    def _open_last_chain_in_mixer(self) -> None:
        if self._last_track_result is None:
            return
        req = build_session_from_chain_result(self._last_track_result, chain_name=self._last_chain_name)
        self.on_open_session(req, str(self._last_track_result.final_output.parent))

    def close(self) -> None:
        self._closing = True
        if self._ui_poll_after_id is not None:
            with contextlib.suppress(tk.TclError, RuntimeError):
                self.after_cancel(self._ui_poll_after_id)
            self._ui_poll_after_id = None
        if self._chain_cancel is not None:
            self._chain_cancel.set()
        self._download_queue.close()
