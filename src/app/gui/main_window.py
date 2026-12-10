import os
import sys
import threading
import tkinter as tk
from collections.abc import Callable, Mapping
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, cast, final

from app.audio.scanner import SUPPORTED_AUDIO_PATTERNS, SUPPORTED_EXTENSIONS, scan_audio_files
from app.audio_engine.client import AudioPlayerClient
from app.audio_engine.contracts import MixerSessionRequest, build_session_from_job, build_session_from_manifest
from app.core.hardware import HardwareDetector
from app.core.i18n import (
    LANGUAGE_DISPLAY_NAMES,
    AppLanguage,
    get_translations,
    set_current_language,
)
from app.core.logging import get_logger
from app.core.paths import get_resources_dir
from app.gui.dialogs.benchmark_dialog import BenchmarkDialog
from app.gui.dialogs.help_dialog import HelpDialog
from app.gui.dialogs.model_selector import ModelSelectorDialog
from app.gui.styles import (
    BTN_WIDTH_PRIMARY,
    COLOR_ACCENT_BLUE,
    COLOR_BG_DARK,
    COLOR_STATUS_SUCCESS,
    COLOR_STATUS_WARNING,
    COLOR_TEXT_MUTED,
    apply_theme,
)
from app.gui.utils import apply_dark_titlebar
from app.gui.widgets.audio_lab_panel import AudioLabPanel
from app.gui.widgets.model_params_panel import ModelParamsPanel, compact_overrides, resolve_export_selection
from app.gui.widgets.queue_panel import QueuePanel
from app.gui.widgets.stem_mixer_panel import StemMixerPanel
from app.inference.benchmark_runner import BenchmarkTask
from app.inference.contracts import (
    ArtifactPolicy,
    ClippingPolicy,
    ConflictPolicy,
    DevicePolicy,
    ExportPolicy,
    SampleRateMode,
)
from app.inference.job import (
    CHUNK_PRESETS,
    Job,
    JobStatus,
    get_chunk_preset_key,
    get_chunk_preset_label,
)
from app.inference.job_builder import (
    COMMON_CONTROL_KEYS,
    apply_option_overrides,
    build_raw_options_for_spec,
    matching_preset_id,
)
from app.inference.options import allowed_precisions, coerce_precision
from app.inference.protocol import AudioExportFormat, InferenceDevice
from app.inference.queue_manager import QueueManager
from app.models.benchmarks import BenchmarkStore
from app.models.contracts import ModelPresetSpec, ModelSpec
from app.models.manager import ModelManager, ModelMetadata
from app.storage.settings import SettingsManager

logger = get_logger(__name__)


@final
class MainWindow(tk.Tk):
    def __init__(self) -> None:
        self.settings_manager = SettingsManager()
        self.settings = self.settings_manager.settings
        set_current_language(self.settings.language)
        t = get_translations()

        super().__init__()
        self.title(t.app_title)

        # Dynamic responsive window geometry based on available screen bounds
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        win_w = min(1000, max(800, int(screen_w * 0.70)))
        win_h = min(840, max(600, int(screen_h * 0.85) - 60))
        pos_x = max(0, (screen_w - win_w) // 2)
        pos_y = max(0, (screen_h - win_h) // 2)

        self.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.minsize(min(800, win_w), min(560, win_h))

        # Set application icon
        icon_path = get_resources_dir() / "icons" / "app.ico"
        if icon_path.exists():
            self.iconbitmap(default=str(icon_path))  # type: ignore[attr-defined]

        apply_dark_titlebar(self)
        apply_theme()
        _ = self.configure(bg=COLOR_BG_DARK)

        self.model_manager = ModelManager()
        self.hardware = HardwareDetector()
        self.benchmark_store = BenchmarkStore(self.model_manager.get_managed_cache_dir().parent / "benchmarks.json")
        self.model_manager.set_measured_vram_provider(self._measured_vram_for)
        self.queue_manager = QueueManager(self.settings, self._on_job_updated)
        self.player_client = AudioPlayerClient()
        self._status_refresh_lock: threading.Lock = threading.Lock()
        self._status_refresh_inflight: bool = False
        self._status_refresh_rerun: bool = False
        self._closing: bool = False
        self._open_selector_dlg: ModelSelectorDialog | None = None

        # Loading screen (fluid relative layout)
        self.loading_frame = ttk.Frame(self)
        self.loading_frame.pack(fill="both", expand=True)

        self.center_frame = ttk.Frame(self.loading_frame)
        self.center_frame.place(relx=0.5, rely=0.5, anchor="center", relwidth=0.5)

        self.loading_pb = ttk.Progressbar(self.center_frame, mode="indeterminate")
        self.loading_pb.pack(fill="x", pady=(0, 8))
        self.loading_pb.start(10)

        self.loading_lbl_var = tk.StringVar(value=t.loading.initializing)
        self.loading_lbl = ttk.Label(
            self.center_frame,
            textvariable=self.loading_lbl_var,
            justify="center",
        )
        self.loading_lbl.pack()

        _ = self.after(100, self._start_background_init)

    # ------------------------------------------------------------------
    # Queue polling
    # ------------------------------------------------------------------

    def _poll_queue(self) -> None:
        self.queue_manager.process_ui_events()
        mixer = getattr(self, "mixer_panel", None)
        if mixer is not None:
            mixer.poll_player_events()
        _ = self.after(50, self._poll_queue)

    # ------------------------------------------------------------------
    # Startup sequence
    # ------------------------------------------------------------------

    def _safe_after(self, ms: int, func: Callable[..., Any], *args: Any) -> None:
        try:
            if self.winfo_exists():
                _ = self.after(ms, func, *args)
        except Exception:
            pass

    def _start_background_init(self) -> None:
        def background_init() -> None:
            t = get_translations()
            self._safe_after(0, lambda: self.loading_lbl_var.set(t.loading.starting_worker))
            success = self.queue_manager.start()
            if success:
                if self.queue_manager.client.ready_payload is not None:
                    self.model_manager.apply_ready_payload(self.queue_manager.client.ready_payload)
                self._safe_after(0, lambda: self.loading_lbl_var.set(t.loading.detecting_hw))
                _ = self.hardware.detect()
                self._safe_after(0, lambda: self.loading_lbl_var.set(t.loading.fetching_registry))
                _ = self.model_manager.fetch_registry()
            self._safe_after(0, lambda: self._on_startup_complete(success))

        threading.Thread(target=background_init, daemon=True).start()

    def _on_startup_complete(self, success: bool) -> None:
        t = get_translations()
        if not success:
            _ = messagebox.showerror(t.app_title, t.loading.worker_start_failed)
            self.destroy()
            return

        # Migrate legacy selected_model IDs and ensure a valid default model on clean startup
        _ = self.settings_manager.migrate_selected_model(self.model_manager.resolve_model_id)
        if self.settings_manager.reconcile_model_ids(self.model_manager.resolve_model_id, self.model_manager.specs.keys()):
            self.settings_manager.save()
        self.model_manager.set_mirror_preference(self.settings.download_mirror)
        if not self.settings.selected_model or self.model_manager.get_model_spec(self.settings.selected_model) is None:
            default_id = self._pick_default_model_id()
            if default_id:
                self.settings.selected_model = default_id
                self.settings_manager.save()

        # Auto-configure CUDA if available and device wasn't explicitly pinned
        if self.hardware.cuda_available and self.settings.device in (InferenceDevice.AUTO.value, ""):
            self.settings.device = InferenceDevice.CUDA.value
            self.settings_manager.save()
            self.queue_manager.device = self.settings.device

        self.loading_pb.stop()
        self.loading_frame.destroy()

        self._build_ui()
        _ = self.hw_label.config(text=self.hardware.get_display_string())
        self._update_chunk_size_options()
        self._update_model_card()

        # If an input folder is already saved, pre-populate queue
        if self.settings.input_folder and Path(self.settings.input_folder).exists():
            self._scan_folder_into_queue(self.settings.input_folder, clear_existing=False)

        self.status_var.set(t.queue.ready)
        _ = self.after(100, self._poll_queue)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        t = get_translations()

        # -------------------------------------------------------------
        # Status Bar (always anchored to the bottom of the window)
        # -------------------------------------------------------------
        status_frame = ttk.Frame(self, padding=(10, 4, 10, 6))
        status_frame.pack(side="bottom", fill="x")

        self.status_var = tk.StringVar(value=t.queue.ready)
        self.status_lbl = ttk.Label(status_frame, textvariable=self.status_var, font=("TkDefaultFont", 9, "bold"))
        self.status_lbl.pack(side="left")

        ttk.Separator(status_frame, orient="vertical").pack(side="left", fill="y", padx=12, pady=2)

        self.hw_label = ttk.Label(status_frame, text=t.queue.gpu_detecting, font=("TkDefaultFont", 9))
        self.hw_label.pack(side="left")

        self.progress_bar = ttk.Progressbar(status_frame, mode="indeterminate")
        self.progress_bar.pack(side="right", padx=(10, 0))

        # -------------------------------------------------------------
        # Main Content Frame
        # -------------------------------------------------------------
        main_frame = ttk.Frame(self, padding=(20, 15, 20, 10))
        main_frame.pack(fill="both", expand=True)

        # -------------------------------------------------------------
        # 1. Top Header Bar (Branding & Global Controls)
        # -------------------------------------------------------------
        header_frame = ttk.Frame(main_frame)
        header_frame.pack(fill="x", pady=(0, 12))

        brand_frame = ttk.Frame(header_frame)
        brand_frame.pack(side="left")

        self.app_title_lbl = ttk.Label(
            brand_frame,
            text=t.app_title,
            font=("TkDefaultFont", 14, "bold"),
        )
        self.app_title_lbl.pack(anchor="w")

        top_actions_frame = ttk.Frame(header_frame)
        top_actions_frame.pack(side="right")

        current_lang_display = LANGUAGE_DISPLAY_NAMES.get(self.settings.language, "English")
        self.lang_var = tk.StringVar(value=current_lang_display)
        self.lang_combo = ttk.Combobox(
            top_actions_frame,
            textvariable=self.lang_var,
            state="readonly",
            values=list(LANGUAGE_DISPLAY_NAMES.values()),
            width=12,
        )
        self.lang_combo.pack(side="left", padx=(0, 8))
        _ = self.lang_combo.bind("<<ComboboxSelected>>", lambda _: self._on_language_change())

        self.btn_help = ttk.Button(
            top_actions_frame,
            text=f"? {t.settings.help}",
            style="Header.TButton",
            command=self._show_help,
        )
        self.btn_help.pack(side="left")

        # -------------------------------------------------------------
        # Workspace Mode Tabs ("Separate & Mix" | "AI Audio Lab")
        # -------------------------------------------------------------
        self.workspace_tabs = ttk.Notebook(main_frame)
        self.workspace_tabs.pack(fill="both", expand=True)
        self.separate_tab = ttk.Frame(self.workspace_tabs, padding=(2, 6, 2, 2))
        self.lab_tab = ttk.Frame(self.workspace_tabs, padding=(4, 8, 4, 4))
        self.workspace_tabs.add(self.separate_tab, text=t.lab.tab_separate)
        self.workspace_tabs.add(self.lab_tab, text=t.lab.tab_lab)
        sep_root = self.separate_tab

        # -------------------------------------------------------------
        # 2. Files & Folders Section
        # -------------------------------------------------------------
        self.io_frame = ttk.LabelFrame(sep_root, text=t.folders.frame_title, padding=10)
        self.io_frame.pack(fill="x", pady=(0, 10))

        # Input folder row
        self.lbl_in_folder = ttk.Label(self.io_frame, text=t.folders.input_folder)
        self.lbl_in_folder.grid(row=0, column=0, sticky="w", pady=4)

        norm_in = os.path.normpath(self.settings.input_folder) if self.settings.input_folder else ""
        self.in_var = tk.StringVar(value=norm_in)
        self.in_entry = ttk.Entry(self.io_frame, textvariable=self.in_var)
        self.in_entry.grid(row=0, column=1, sticky="ew", padx=6, pady=4)
        _ = self.in_entry.bind("<FocusOut>", self._on_in_folder_edited)
        _ = self.in_entry.bind("<Return>", self._on_in_folder_edited)

        in_btns_frame = ttk.Frame(self.io_frame)
        in_btns_frame.grid(row=0, column=2, sticky="e", pady=4)
        self.btn_browse_in = ttk.Button(
            in_btns_frame,
            text=t.folders.browse,
            style="Compact.TButton",
            command=self._browse_in,
        )
        self.btn_browse_in.pack(side="left", padx=(0, 4))
        self.btn_add_files = ttk.Button(
            in_btns_frame,
            text=f"+ {t.folders.add_files}",
            style="Compact.TButton",
            command=self._on_add_files_clicked,
        )
        self.btn_add_files.pack(side="left", padx=(0, 4))
        self.btn_rescan_in = ttk.Button(
            in_btns_frame,
            text="↻",
            style="Icon.TButton",
            command=self._rescan_input_folder,
        )
        self.btn_rescan_in.pack(side="left", padx=(0, 4))
        self.btn_open_in = ttk.Button(
            in_btns_frame,
            text="↗",
            style="Icon.TButton",
            command=lambda: self._open_dir_in_explorer(self.in_var.get()),
        )
        self.btn_open_in.pack(side="left")

        # Output folder row
        self.lbl_out_folder = ttk.Label(self.io_frame, text=t.folders.output_folder)
        self.lbl_out_folder.grid(row=1, column=0, sticky="w", pady=4)

        norm_out = os.path.normpath(self.settings.output_folder) if self.settings.output_folder else ""
        self.out_var = tk.StringVar(value=norm_out)
        self.out_entry = ttk.Entry(self.io_frame, textvariable=self.out_var)
        self.out_entry.grid(row=1, column=1, sticky="ew", padx=6, pady=4)
        _ = self.out_entry.bind("<FocusOut>", self._on_out_folder_edited)
        _ = self.out_entry.bind("<Return>", self._on_out_folder_edited)

        out_btns_frame = ttk.Frame(self.io_frame)
        out_btns_frame.grid(row=1, column=2, sticky="ew", pady=4)
        self.btn_browse_out = ttk.Button(
            out_btns_frame,
            text=t.folders.browse,
            style="Compact.TButton",
            command=self._browse_out,
        )
        self.btn_browse_out.pack(side="left")
        self.btn_open_out = ttk.Button(
            out_btns_frame,
            text="↗",
            style="Icon.TButton",
            command=lambda: self._open_dir_in_explorer(self.out_var.get()),
        )
        self.btn_open_out.pack(side="right")

        _ = self.io_frame.columnconfigure(1, weight=1)

        # -------------------------------------------------------------
        # 3. Model Information Card
        # -------------------------------------------------------------
        self.model_frame = ttk.LabelFrame(sep_root, text=t.model.frame_title, padding=12)
        self.model_frame.pack(fill="x", pady=(0, 10))

        model_content = ttk.Frame(self.model_frame)
        model_content.pack(fill="x")

        model_info_box = ttk.Frame(model_content)
        model_info_box.pack(side="left", fill="x", expand=True)

        self.model_title_var = tk.StringVar(value="")
        self.model_title_lbl = ttk.Label(
            model_info_box,
            textvariable=self.model_title_var,
            font=("TkDefaultFont", 11, "bold"),
        )
        self.model_title_lbl.pack(anchor="w")

        self.model_badges_frame = ttk.Frame(model_info_box)
        self.model_badges_frame.pack(anchor="w", pady=(4, 0))

        self.badge_category_var = tk.StringVar(value="")
        self.badge_category_lbl = ttk.Label(
            self.model_badges_frame,
            textvariable=self.badge_category_var,
            font=("TkDefaultFont", 9),
            foreground=COLOR_ACCENT_BLUE,
        )
        self.badge_category_lbl.pack(side="left", padx=(0, 12))

        self.badge_stems_var = tk.StringVar(value="")
        self.badge_stems_lbl = ttk.Label(
            self.model_badges_frame,
            textvariable=self.badge_stems_var,
            font=("TkDefaultFont", 9),
            foreground=COLOR_TEXT_MUTED,
        )
        self.badge_stems_lbl.pack(side="left", padx=(0, 12))

        self.badge_status_var = tk.StringVar(value="")
        self.badge_status_lbl = ttk.Label(
            self.model_badges_frame,
            textvariable=self.badge_status_var,
            font=("TkDefaultFont", 9),
        )
        self.badge_status_lbl.pack(side="left")

        self.btn_change_model = ttk.Button(
            model_content,
            text=t.model.change_model,
            style="Action.TButton",
            command=self._change_model,
        )
        self.btn_change_model.pack(side="right", padx=(10, 0))

        # -------------------------------------------------------------
        # 4. Settings Section (2x2 Grid + Overlap Slider)
        # -------------------------------------------------------------
        self.adv_frame = ttk.LabelFrame(sep_root, text=t.settings.frame_title, padding=10)
        self.adv_frame.pack(fill="x", pady=(0, 10))

        # Grid row 0
        self.lbl_device = ttk.Label(self.adv_frame, text=t.settings.device)
        self.lbl_device.grid(row=0, column=0, sticky="w", pady=4, padx=5)
        self.device_var = tk.StringVar(value=self.settings.device)
        device_combo = ttk.Combobox(
            self.adv_frame,
            textvariable=self.device_var,
            state="readonly",
            values=[d.value for d in InferenceDevice],
            width=14,
        )
        device_combo.grid(row=0, column=1, sticky="w", pady=4, padx=5)
        _ = device_combo.bind("<<ComboboxSelected>>", lambda _: self._on_device_changed())

        self.lbl_vram = ttk.Label(self.adv_frame, text=t.settings.vram_limit)
        self.lbl_vram.grid(row=0, column=2, sticky="w", pady=4, padx=15)
        vram_str = f"{self.settings.vram_limit:.1f}".rstrip("0").rstrip(".") if self.settings.vram_limit > 0 else "0"
        self.vram_var = tk.StringVar(value=vram_str)
        vram_prec_frame = ttk.Frame(self.adv_frame)
        vram_prec_frame.grid(row=0, column=3, sticky="w", pady=4, padx=5)
        vram_entry = ttk.Entry(vram_prec_frame, textvariable=self.vram_var, width=10)
        vram_entry.pack(side="left")
        _ = vram_entry.bind("<FocusOut>", lambda _: self._save_settings())

        self.lbl_precision = ttk.Label(vram_prec_frame, text=t.settings.precision)
        self.lbl_precision.pack(side="left", padx=(15, 4))
        self.precision_var = tk.StringVar(value=self._precision_display(self.settings.precision))
        self.precision_combo = ttk.Combobox(
            vram_prec_frame, textvariable=self.precision_var, state="readonly", width=8
        )
        self.precision_combo.pack(side="left")
        _ = self.precision_combo.bind("<<ComboboxSelected>>", lambda _: self._on_precision_selected())

        # Grid row 1
        self.lbl_chunk = ttk.Label(self.adv_frame, text=t.settings.chunk_size)
        self.lbl_chunk.grid(row=1, column=0, sticky="w", pady=4, padx=5)
        self.chunk_var = tk.StringVar(value=get_chunk_preset_label(self.settings.chunk_size_preset))
        self.chunk_combo = ttk.Combobox(
            self.adv_frame, textvariable=self.chunk_var, state="readonly", width=22
        )
        self.chunk_combo.grid(row=1, column=1, sticky="w", pady=4, padx=5)
        _ = self.chunk_combo.bind("<<ComboboxSelected>>", lambda _: self._on_common_param_changed())

        self.lbl_format = ttk.Label(self.adv_frame, text=t.settings.export_format)
        self.lbl_format.grid(row=1, column=2, sticky="w", pady=4, padx=15)
        self.format_var = tk.StringVar(value=self.settings.export_format)
        format_combo = ttk.Combobox(
            self.adv_frame,
            textvariable=self.format_var,
            state="readonly",
            values=[f.value for f in AudioExportFormat],
            width=20,
        )
        format_combo.grid(row=1, column=3, sticky="w", pady=4, padx=5)
        _ = format_combo.bind("<<ComboboxSelected>>", lambda _: self._save_settings())

        # Grid row 2: Overlap Slider (strictly in Column 1, proportional to combos, without pixel hardcode)
        self.lbl_overlap = ttk.Label(self.adv_frame, text=t.settings.overlap)
        self.lbl_overlap.grid(row=2, column=0, sticky="w", pady=(10, 4), padx=5)

        overlap_container = ttk.Frame(self.adv_frame)
        overlap_container.grid(row=2, column=1, sticky="ew", pady=(10, 4), padx=5)

        self.lbl_speed = ttk.Label(overlap_container, text=t.settings.speed, font=("TkDefaultFont", 8))
        self.lbl_speed.pack(side="left")

        self.overlap_var = tk.IntVar(value=self.settings.overlap)
        self.overlap_scale = ttk.Scale(
            overlap_container,
            from_=2,
            to=8,
            variable=self.overlap_var,
            command=self._on_overlap_change,
        )
        self.overlap_scale.pack(side="left", fill="x", expand=True, padx=8)
        _ = self.overlap_scale.bind("<ButtonRelease-1>", lambda _: self._on_common_param_changed())

        self.lbl_quality = ttk.Label(overlap_container, text=t.settings.quality, font=("TkDefaultFont", 8))
        self.lbl_quality.pack(side="left", padx=(0, 4))

        # Grid row 2 right: TTA, Batch Size, Offline Mode
        extra_opts = ttk.Frame(self.adv_frame)
        extra_opts.grid(row=2, column=2, columnspan=2, sticky="w", pady=(10, 4), padx=15)

        self.tta_var = tk.BooleanVar(value=bool(self.settings.tta))
        self.chk_tta = ttk.Checkbutton(
            extra_opts,
            text=t.settings.tta,
            variable=self.tta_var,
            command=self._on_common_param_changed,
        )
        self.chk_tta.pack(side="left", padx=(0, 12))

        self.lbl_batch = ttk.Label(extra_opts, text=t.settings.batch_size)
        self.lbl_batch.pack(side="left", padx=(0, 4))
        self.batch_var = tk.StringVar(value=str(max(1, int(self.settings.batch_size))))
        self.batch_combo = ttk.Combobox(
            extra_opts,
            textvariable=self.batch_var,
            state="readonly",
            values=["1", "2", "4", "8"],
            width=4,
        )
        self.batch_combo.pack(side="left", padx=(0, 12))
        _ = self.batch_combo.bind("<<ComboboxSelected>>", lambda _: self._on_common_param_changed())

        self.offline_var = tk.BooleanVar(value=bool(self.settings.offline_mode))
        self.chk_offline = ttk.Checkbutton(
            extra_opts,
            text=t.settings.offline_mode,
            variable=self.offline_var,
            command=self._save_settings,
        )
        self.chk_offline.pack(side="left")

        # Grid row 3: Sample Rate, Conflict Policy, Clipping Policy
        self.lbl_sr_mode = ttk.Label(self.adv_frame, text=t.settings.sample_rate_mode)
        self.lbl_sr_mode.grid(row=3, column=0, sticky="w", pady=4, padx=5)
        self.sr_mode_var = tk.StringVar(value=self.settings.sample_rate_mode)
        sr_combo = ttk.Combobox(
            self.adv_frame,
            textvariable=self.sr_mode_var,
            state="readonly",
            values=[m.value for m in SampleRateMode],
            width=18,
        )
        sr_combo.grid(row=3, column=1, sticky="w", pady=4, padx=5)
        _ = sr_combo.bind("<<ComboboxSelected>>", lambda _: self._save_settings())

        policies_right = ttk.Frame(self.adv_frame)
        policies_right.grid(row=3, column=2, columnspan=2, sticky="w", pady=4, padx=15)

        self.lbl_conflict = ttk.Label(policies_right, text=t.settings.conflict_policy)
        self.lbl_conflict.pack(side="left", padx=(0, 4))
        self.conflict_var = tk.StringVar(value=self.settings.conflict_policy)
        conflict_combo = ttk.Combobox(
            policies_right,
            textvariable=self.conflict_var,
            state="readonly",
            values=[c.value for c in ConflictPolicy],
            width=15,
        )
        conflict_combo.pack(side="left", padx=(0, 10))
        _ = conflict_combo.bind("<<ComboboxSelected>>", lambda _: self._save_settings())

        self.lbl_clipping = ttk.Label(policies_right, text=t.settings.clipping_policy)
        self.lbl_clipping.pack(side="left", padx=(0, 4))
        self.clipping_var = tk.StringVar(value=self.settings.clipping_policy)
        clipping_combo = ttk.Combobox(
            policies_right,
            textvariable=self.clipping_var,
            state="readonly",
            values=[c.value for c in ClippingPolicy],
            width=13,
        )
        clipping_combo.pack(side="left")
        _ = clipping_combo.bind("<<ComboboxSelected>>", lambda _: self._save_settings())

        _ = self.adv_frame.columnconfigure(3, weight=1)

        # -------------------------------------------------------------
        # 4b. Per-architecture parameters, presets & export stems
        # -------------------------------------------------------------
        self.params_panel = ModelParamsPanel(
            sep_root,
            on_values_changed=self._on_model_params_changed,
            on_preset_selected=self._apply_preset,
            on_reset=self._reset_model_params,
            on_export_changed=self._on_export_changed,
        )
        self.params_panel.pack(fill="x", pady=(0, 10))

        # -------------------------------------------------------------
        # 6. Action Bar & Transform Control (anchored to bottom of main_frame)
        # -------------------------------------------------------------
        action_bar = ttk.Frame(sep_root)
        action_bar.pack(side="bottom", fill="x", pady=(8, 0))

        self.btn_toggle_mixer = ttk.Button(
            action_bar,
            text=t.preview.btn_mixer,
            command=self._toggle_mixer_panel,
            style="Action.TButton",
        )
        self.btn_toggle_mixer.pack(side="left")

        self.btn_start = ttk.Button(
            action_bar,
            text=f"▶ {t.queue.start_transform}",
            command=self._start_stop_toggle,
            style="Accent.TButton",
            width=BTN_WIDTH_PRIMARY,
        )
        self.btn_start.pack(side="right")

        # -------------------------------------------------------------
        # 5b. Audio Preview & Stem Mixer (dockable above action_bar)
        # -------------------------------------------------------------
        self.mixer_panel = StemMixerPanel(
            sep_root,
            client=self.player_client,
            initial_master_volume=self.settings.preview_master_volume,
            initial_level_match=self.settings.preview_level_match,
            on_settings_changed=self._on_mixer_settings_changed,
            on_close_requested=lambda: self._show_mixer_panel(False),
        )
        self._mixer_visible: bool = False

        # -------------------------------------------------------------
        # 5. Processing Queue Section (takes all remaining space)
        # -------------------------------------------------------------
        self.queue_panel = QueuePanel(sep_root)
        self.queue_panel.queue_manager = self.queue_manager
        self.queue_panel.on_files_dropped = self._on_paths_dropped
        self.queue_panel.on_listen_job = self._open_job_in_mixer
        self.queue_panel.on_analyze_job = self._analyze_job_in_lab
        self.queue_panel.pack(fill="both", expand=True, pady=(0, 4))

        # -------------------------------------------------------------
        # AI Audio Lab Workspace Tab
        # -------------------------------------------------------------
        self.lab_panel = AudioLabPanel(
            self.lab_tab,
            settings_manager=self.settings_manager,
            model_manager=self.model_manager,
            queue_manager=self.queue_manager,
            on_open_session=self._open_session_in_mixer,
        )
        self.lab_panel.pack(fill="both", expand=True)

    # ------------------------------------------------------------------
    # Settings & Localization
    # ------------------------------------------------------------------

    def _on_language_change(self) -> None:
        display_name = self.lang_var.get()
        code = next((k for k, v in LANGUAGE_DISPLAY_NAMES.items() if v == display_name), AppLanguage.EN)
        self.settings.language = code
        set_current_language(code)
        self._save_settings()
        self._refresh_ui_translations()

    def _refresh_ui_translations(self) -> None:
        t = get_translations()
        self.title(t.app_title)
        _ = self.app_title_lbl.config(text=t.app_title)
        _ = self.io_frame.config(text=t.folders.frame_title)
        _ = self.lbl_in_folder.config(text=t.folders.input_folder)
        _ = self.btn_browse_in.config(text=t.folders.browse)
        _ = self.btn_add_files.config(text=f"+ {t.folders.add_files}")
        _ = self.lbl_out_folder.config(text=t.folders.output_folder)
        _ = self.btn_browse_out.config(text=t.folders.browse)
        _ = self.model_frame.config(text=t.model.frame_title)
        _ = self.btn_change_model.config(text=t.model.change_model)
        _ = self.adv_frame.config(text=t.settings.frame_title)
        _ = self.lbl_device.config(text=t.settings.device)
        _ = self.lbl_vram.config(text=t.settings.vram_limit)
        _ = self.lbl_chunk.config(text=t.settings.chunk_size)
        _ = self.lbl_format.config(text=t.settings.export_format)
        _ = self.btn_help.config(text=f"? {t.settings.help}")
        _ = self.lbl_overlap.config(text=t.settings.overlap)
        _ = self.chk_tta.config(text=t.settings.tta)
        _ = self.lbl_batch.config(text=t.settings.batch_size)
        _ = self.chk_offline.config(text=t.settings.offline_mode)
        _ = self.lbl_sr_mode.config(text=t.settings.sample_rate_mode)
        _ = self.lbl_conflict.config(text=t.settings.conflict_policy)
        _ = self.lbl_clipping.config(text=t.settings.clipping_policy)
        _ = self.lbl_speed.config(text=t.settings.speed)
        _ = self.lbl_quality.config(text=t.settings.quality)
        _ = self.lbl_precision.config(text=t.settings.precision)
        self.params_panel.refresh_translations()

        self.queue_panel.refresh_translations()
        _ = self.btn_toggle_mixer.config(text=t.preview.btn_mixer)
        self.mixer_panel.refresh_translations()
        _ = cast(Any, self.workspace_tabs).tab(self.separate_tab, text=t.lab.tab_separate)
        _ = cast(Any, self.workspace_tabs).tab(self.lab_tab, text=t.lab.tab_lab)
        self.lab_panel.refresh_translations()
        self._update_start_button()
        self._update_model_card()
        _ = self.hw_label.config(text=self.hardware.get_display_string())
        if not self.queue_manager.is_running:
            self.status_var.set(t.queue.ready)

    def _update_chunk_size_options(self) -> None:
        vram = self.hardware.vram_gb
        limit = self.settings.vram_limit
        if 0 < limit < vram:
            vram = float(limit)

        options = [p.label for p in CHUNK_PRESETS if vram == 0 or p.min_vram_gb <= vram]
        self.chunk_combo["values"] = options
        curr_label = get_chunk_preset_label(self.settings.chunk_size_preset)
        if curr_label not in options:
            self.settings.chunk_size_preset = "Auto"
            self.chunk_var.set("Auto")
        else:
            self.chunk_var.set(curr_label)

    def _on_overlap_change(self, val: str) -> None:
        v = round(float(val))
        self.overlap_var.set(v)

    def _browse_in(self) -> None:
        d = filedialog.askdirectory(initialdir=self.settings.input_folder)
        if d:
            norm_d = os.path.normpath(d)
            self.in_var.set(norm_d)
            self.settings.input_folder = norm_d
            self._save_settings()
            self._scan_folder_into_queue(norm_d, clear_existing=True)

    def _on_in_folder_edited(self, event: Any = None) -> None:
        val = self.in_var.get().strip()
        norm_d = os.path.normpath(val) if val else ""
        if norm_d != self.settings.input_folder:
            self.settings.input_folder = norm_d
            self._save_settings()
            if norm_d and Path(norm_d).is_dir():
                self._scan_folder_into_queue(norm_d, clear_existing=True)

    def _rescan_input_folder(self) -> None:
        if self.settings.input_folder and Path(self.settings.input_folder).is_dir():
            self._scan_folder_into_queue(self.settings.input_folder, clear_existing=True)

    def _browse_out(self) -> None:
        d = filedialog.askdirectory(initialdir=self.settings.output_folder)
        if d:
            norm_d = os.path.normpath(d)
            self.out_var.set(norm_d)
            self.settings.output_folder = norm_d
            self._save_settings()

    def _on_out_folder_edited(self, event: Any = None) -> None:
        val = self.out_var.get().strip()
        norm_d = os.path.normpath(val) if val else ""
        if norm_d != self.settings.output_folder:
            self.settings.output_folder = norm_d
            self._save_settings()

    def _open_dir_in_explorer(self, folder_str: str) -> None:
        if not folder_str:
            return
        p = Path(folder_str)
        if p.exists() and sys.platform == "win32":
            _ = os.startfile(p)  # type: ignore[attr-defined]

    def _save_settings(self) -> None:
        self.settings.device = self.device_var.get()
        self.settings.chunk_size_preset = get_chunk_preset_key(self.chunk_var.get())
        self.settings.overlap = self.overlap_var.get()
        self.settings.tta = bool(self.tta_var.get())
        try:
            self.settings.batch_size = max(1, min(16, int(self.batch_var.get())))
        except ValueError:
            self.settings.batch_size = 1
            self.batch_var.set("1")
        self.settings.offline_mode = bool(self.offline_var.get())
        self.settings.sample_rate_mode = self.sr_mode_var.get()
        self.settings.conflict_policy = self.conflict_var.get()
        self.settings.clipping_policy = self.clipping_var.get()
        self.settings.export_format = self.format_var.get()
        try:
            old_limit = self.settings.vram_limit
            new_limit = max(0.0, float(self.vram_var.get()))
            self.settings.vram_limit = new_limit
            if old_limit != new_limit:
                self._update_chunk_size_options()
        except ValueError:
            self.settings.vram_limit = 0.0
            self.vram_var.set("0")
        self.settings_manager.save()
        self.queue_manager.settings = self.settings
        self.queue_manager.device = self.settings.device

    # ------------------------------------------------------------------
    # Model Card
    # ------------------------------------------------------------------

    def _pick_default_model_id(self) -> str:
        all_models = self.model_manager.get_all_models()
        installed = next((m.id for m in all_models if m.installed), None)
        if installed:
            return installed
        for preferred in ("roformer-model-bs-roformer-sw-by-jarredou", "demucs.htdemucs"):
            spec = self.model_manager.get_model_spec(preferred)
            if spec is not None:
                return spec.id
        return all_models[0].id if all_models else ""

    def _schedule_installed_status_refresh(self) -> None:
        """Runs heavy SHA-256 weight verification off the Tk thread and updates UI via _safe_after."""
        with self._status_refresh_lock:
            if self._closing:
                return
            if self._status_refresh_inflight:
                self._status_refresh_rerun = True
                return
            self._status_refresh_inflight = True

        def _worker() -> None:
            try:
                while True:
                    self.model_manager.refresh_installed_status()
                    self._safe_after(0, self._update_model_card)
                    with self._status_refresh_lock:
                        if self._closing or not self._status_refresh_rerun:
                            self._status_refresh_inflight = False
                            return
                        self._status_refresh_rerun = False
            except Exception:
                with self._status_refresh_lock:
                    self._status_refresh_inflight = False

        threading.Thread(target=_worker, daemon=True).start()

    def _change_model(self) -> None:
        self._schedule_installed_status_refresh()
        dlg = ModelSelectorDialog(
            self,
            self.model_manager,
            self.settings.selected_model,
            cuda_available=self.hardware.cuda_available,
            vram_gb=self.hardware.vram_gb,
            vram_limit_gb=max(0.0, float(self.settings.vram_limit)),
            offline_mode=bool(self.settings.offline_mode),
            settings_manager=self.settings_manager,
            busy_model_ids=self.queue_manager.busy_model_ids,
            on_models_changed=self._update_model_card,
            on_benchmark=self._open_benchmark,
        )
        self._open_selector_dlg = dlg
        try:
            self.wait_window(dlg)
        finally:
            self._open_selector_dlg = None
        if dlg.active_model_removed and self.model_manager.get_model_spec(dlg.selected_model_id) is None:
            self.settings.selected_model = self._pick_default_model_id()
            self._save_settings()
            self._update_model_card()
        elif dlg.selected_model_id != self.settings.selected_model:
            self.settings.selected_model = dlg.selected_model_id
            self._save_settings()
            self._update_model_card()
            if not self.queue_manager.is_running:
                has_pending = any(j.status == JobStatus.PENDING for j in self.queue_manager.jobs)
                if not has_pending and self.settings.input_folder and Path(self.settings.input_folder).is_dir():
                    self._scan_folder_into_queue(self.settings.input_folder, clear_existing=True)
        self._apply_hub_preset(dlg.selected_preset_id)

    def _update_architecture_controls(self) -> None:
        """Enables only controls actually supported by the selected model's parameter schema."""
        spec = self.model_manager.get_model_spec(self.settings.selected_model) if self.settings.selected_model else None
        schema: Mapping[str, object] = spec.parameter_schema if spec is not None else {}
        roformer_active = "chunk_preset" in schema
        _ = self.chunk_combo.config(state="readonly" if roformer_active else "disabled")
        _ = self.overlap_scale.config(state="normal" if roformer_active else "disabled")
        _ = self.chk_tta.config(state="normal" if "tta" in schema else "disabled")
        _ = self.batch_combo.config(state="readonly" if "batch_size" in schema else "disabled")

    def _update_model_card(self) -> None:
        dlg = getattr(self, "_open_selector_dlg", None)
        if dlg is not None:
            dlg.refresh_statuses()
        t = get_translations()
        model: ModelMetadata | None = self.model_manager.get_model(self.settings.selected_model)
        if model:
            self.model_title_var.set(model.name)
            arch_tag = f"  ({model.architecture})" if model.architecture else ""
            self.badge_category_var.set(f"{t.model.category_prefix} [{model.category}]{arch_tag}")
            stems_str = ", ".join(model.stems)
            self.badge_stems_var.set(f"{t.model.stems_prefix} {stems_str}")
            if model.installed:
                self.badge_status_var.set(t.model.status_installed)
                _ = self.badge_status_lbl.config(foreground=COLOR_STATUS_SUCCESS)
            else:
                self.badge_status_var.set(t.model.status_online)
                _ = self.badge_status_lbl.config(foreground=COLOR_STATUS_WARNING)
        elif self.settings.selected_model:
            self.model_title_var.set(self.settings.selected_model)
            self.badge_category_var.set("")
            self.badge_stems_var.set("")
            self.badge_status_var.set("")
        else:
            self.model_title_var.set(t.model.no_model)
            self.badge_category_var.set("")
            self.badge_stems_var.set("")
            self.badge_status_var.set("")
        self._update_architecture_controls()
        self._refresh_model_params()
        self._update_precision_options()

    # ------------------------------------------------------------------
    # Queue Management & Actions
    # ------------------------------------------------------------------

    def _enqueue_file_async(self, input_file: str, base_out: str) -> bool:
        """Captures current UI settings and prepares an immutable JobRequestSnapshot off the Tk thread."""
        model_id = self.settings.selected_model
        spec = self.model_manager.get_model_spec(model_id) if model_id else None
        if spec is None:
            t = get_translations()
            _ = messagebox.showwarning(t.model.frame_title, t.model.err_no_model_selected)
            return False
        raw_opts = self._effective_options(spec)
        export_stems, derived = resolve_export_selection(
            spec,
            self.settings.export_stems_by_model.get(spec.id),
            self.settings.derived_outputs_by_model.get(spec.id),
        )
        try:
            dev_enum = InferenceDevice(self.settings.device)
        except ValueError:
            dev_enum = InferenceDevice.AUTO
        precision = coerce_precision(self.settings.precision, self._allowed_precisions(spec))
        try:
            fmt_enum = AudioExportFormat(self.settings.export_format)
        except ValueError:
            fmt_enum = AudioExportFormat.WAV_32_FLOAT
        try:
            sr_enum = SampleRateMode(self.settings.sample_rate_mode)
        except ValueError:
            sr_enum = SampleRateMode.MODEL_NATIVE
        try:
            conflict_enum = ConflictPolicy(self.settings.conflict_policy)
        except ValueError:
            conflict_enum = ConflictPolicy.NEW_RUN_DIR
        try:
            clipping_enum = ClippingPolicy(self.settings.clipping_policy)
        except ValueError:
            clipping_enum = ClippingPolicy.WARN_ONLY

        _ = self.queue_manager.enqueue_async(
            input_file=input_file,
            model_spec=spec,
            raw_options=raw_opts,
            device_policy=DevicePolicy(
                requested_device=dev_enum,
                vram_limit_gb=max(0.0, float(self.settings.vram_limit)),
                precision=precision,
            ),
            artifact_policy=ArtifactPolicy(offline_mode=bool(self.settings.offline_mode)),
            export_policy=ExportPolicy(
                format=fmt_enum,
                sample_rate_mode=sr_enum,
                conflict_policy=conflict_enum,
                clipping_policy=clipping_enum,
            ),
            base_output_dir=base_out,
            derived_outputs_enabled=derived,
            export_stems=export_stems,
        )
        return True

    # ------------------------------------------------------------------
    # Per-architecture parameters, presets, precision, export stems
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Benchmark (M4)
    # ------------------------------------------------------------------

    def _measured_vram_for(self, model_id: str) -> float | None:
        spec = self.model_manager.get_model_spec(model_id)
        gpu = self.hardware.gpu_name if self.hardware.cuda_available else None
        return self.benchmark_store.measured_vram_gb(
            model_id,
            spec_digest=spec.spec_digest() if spec is not None else None,
            gpu_name=gpu if gpu and gpu != "Unknown" else None,
        )

    def _queue_busy(self) -> bool:
        return (
            self.queue_manager.is_running
            or self.queue_manager.has_pending_preparations()
            or any(j.status == JobStatus.PENDING for j in self.queue_manager.jobs)
        )

    def _benchmark_task(self, spec: ModelSpec) -> BenchmarkTask:
        try:
            dev_enum = InferenceDevice(self.settings.device)
        except ValueError:
            dev_enum = InferenceDevice.AUTO
        return BenchmarkTask(
            spec=spec,
            raw_options=self._effective_options(spec),
            device_policy=DevicePolicy(
                requested_device=dev_enum,
                vram_limit_gb=max(0.0, float(self.settings.vram_limit)),
                precision=coerce_precision(self.settings.precision, self._allowed_precisions(spec)),
            ),
            artifact_policy=ArtifactPolicy(offline_mode=bool(self.settings.offline_mode)),
        )

    def _open_benchmark(self, parent: tk.Toplevel, model_ids: list[str]) -> None:
        specs = [s for s in (self.model_manager.get_model_spec(mid) for mid in model_ids) if s is not None]
        if not specs:
            return
        dlg = BenchmarkDialog(
            parent,
            tasks=[self._benchmark_task(s) for s in specs],
            queue_manager=self.queue_manager,
            store=self.benchmark_store,
            is_queue_busy=self._queue_busy,
            on_finished=self._update_model_card,
            on_open_in_mixer=self._open_manifest_in_mixer,
            initial_dir=self.settings.input_folder,
        )
        _ = dlg.grab_set()
        parent.wait_window(dlg)

    def _selected_spec(self) -> ModelSpec | None:
        mid = self.settings.selected_model
        return self.model_manager.get_model_spec(mid) if mid else None

    def _saved_overrides(self, spec: ModelSpec) -> dict[str, int | float | bool | str | None]:
        return dict(self.settings.arch_overrides.get(spec.architecture, {}))

    def _effective_options(self, spec: ModelSpec) -> dict[str, object]:
        return build_raw_options_for_spec(
            spec,
            chunk_size_preset=self.settings.chunk_size_preset,
            overlap=int(self.settings.overlap),
            tta=bool(self.settings.tta),
            batch_size=int(self.settings.batch_size),
            overrides=self._saved_overrides(spec),
        )

    def _refresh_model_params(self) -> None:
        panel = getattr(self, "params_panel", None)
        if panel is None:
            return
        spec = self._selected_spec()
        if spec is None:
            panel.set_model(None, {}, export_stems=None, derived_outputs=None)
            panel.set_preset_indicator(None)
            return
        defaults: dict[str, int | float | bool | str | None] = {
            k: f.default for k, f in spec.parameter_schema.items()
        }
        values = apply_option_overrides(spec, defaults, self._saved_overrides(spec))
        export_stems, derived = resolve_export_selection(
            spec,
            self.settings.export_stems_by_model.get(spec.id),
            self.settings.derived_outputs_by_model.get(spec.id),
        )
        panel.set_model(
            spec,
            {k: v for k, v in values.items() if v is None or isinstance(v, (int, float, bool, str))},
            export_stems=export_stems,
            derived_outputs=derived,
        )
        self._update_preset_indicator()

    def _update_preset_indicator(self) -> None:
        spec = self._selected_spec()
        if spec is None:
            return
        self.params_panel.set_preset_indicator(matching_preset_id(spec, self._effective_options(spec)))

    def _on_common_param_changed(self) -> None:
        self._save_settings()
        self._update_preset_indicator()

    def _on_model_params_changed(self) -> None:
        spec = self._selected_spec()
        if spec is None:
            return
        compact = compact_overrides(spec, self.params_panel.values())
        if compact:
            self.settings.arch_overrides[spec.architecture] = compact
        else:
            _ = self.settings.arch_overrides.pop(spec.architecture, None)
        self.settings_manager.save()
        self._update_preset_indicator()

    def _reset_model_params(self) -> None:
        spec = self._selected_spec()
        if spec is None:
            return
        _ = self.settings.arch_overrides.pop(spec.architecture, None)
        self.settings_manager.save()
        self._refresh_model_params()

    def _apply_preset(self, preset: ModelPresetSpec) -> None:
        """Applies preset options: shared keys go to the main controls, the rest to arch overrides."""
        spec = self._selected_spec()
        if spec is None:
            return
        opts = preset.options
        if "chunk_preset" in opts:
            token = str(opts["chunk_preset"]).lower()
            key = next((p.key for p in CHUNK_PRESETS if p.key.lower() == token), "Auto")
            self.chunk_var.set(get_chunk_preset_label(key))
        if "roformer_overlap" in opts and isinstance(opts["roformer_overlap"], int):
            self.overlap_var.set(int(opts["roformer_overlap"]))
        if "batch_size" in opts and isinstance(opts["batch_size"], int):
            self.batch_var.set(str(opts["batch_size"]))
        if "tta" in opts:
            self.tta_var.set(bool(opts["tta"]))
        extra = {k: v for k, v in opts.items() if k not in COMMON_CONTROL_KEYS and k in spec.parameter_schema}
        if extra:
            merged = {**self.params_panel.values(), **extra}
            self.params_panel.set_values(merged)
            compact = compact_overrides(spec, merged)
            if compact:
                self.settings.arch_overrides[spec.architecture] = compact
            else:
                _ = self.settings.arch_overrides.pop(spec.architecture, None)
        self._save_settings()
        self._update_preset_indicator()

    def _apply_hub_preset(self, preset_id: str | None) -> None:
        if not preset_id:
            return
        spec = self._selected_spec()
        if spec is None:
            return
        preset = next((p for p in spec.presets if p.id == preset_id), None)
        if preset is not None:
            self._apply_preset(preset)

    def _on_export_changed(self) -> None:
        spec = self._selected_spec()
        if spec is None:
            return
        stems, derived = self.params_panel.export_selection()
        if tuple(stems) == spec.stems:
            _ = self.settings.export_stems_by_model.pop(spec.id, None)
        else:
            self.settings.export_stems_by_model[spec.id] = stems
        default_derived = [d.name for d in spec.derived_outputs if d.default_enabled]
        if derived == default_derived:
            _ = self.settings.derived_outputs_by_model.pop(spec.id, None)
        else:
            self.settings.derived_outputs_by_model[spec.id] = derived
        self.settings_manager.save()

    @staticmethod
    def _precision_display(value: str) -> str:
        return get_translations().settings.precision_auto if value == "auto" else value.upper()

    def _precision_value(self, display: str) -> str:
        if display == get_translations().settings.precision_auto:
            return "auto"
        token = display.strip().lower()
        return token if token in ("fp32", "fp16", "bf16") else "auto"

    def _allowed_precisions(self, spec: ModelSpec | None) -> tuple[str, ...]:
        if spec is None:
            return ("auto",)
        return allowed_precisions(spec.backend_id, self.settings.device, cuda_available=self.hardware.cuda_available)

    def _update_precision_options(self) -> None:
        combo = getattr(self, "precision_combo", None)
        if combo is None:
            return
        allowed = self._allowed_precisions(self._selected_spec())
        combo["values"] = [self._precision_display(p) for p in allowed]
        effective = coerce_precision(self.settings.precision, allowed)
        self.precision_var.set(self._precision_display(effective))
        if effective != self.settings.precision:
            # Keep the saved choice (another model/device may support it) but tell the user what will be used.
            t = get_translations().settings
            self.params_panel.status_var.set(t.precision_fallback_fmt.format(prec=self.settings.precision.upper()))

    def _on_precision_selected(self) -> None:
        self.settings.precision = self._precision_value(self.precision_var.get())
        self.settings_manager.save()

    def _on_device_changed(self) -> None:
        self._save_settings()
        self._update_precision_options()

    def _on_add_files_clicked(self) -> None:
        t = get_translations()
        filetypes = [
            (t.queue.file_filter_audio, SUPPORTED_AUDIO_PATTERNS),
            ("All Files", "*.*"),
        ]
        files = filedialog.askopenfilenames(
            title=t.queue.select_files_title,
            filetypes=filetypes,
            initialdir=self.settings.input_folder or None,
        )
        if files:
            out_d = self._get_effective_output_dir()
            for f in files:
                if not self._enqueue_file_async(f, out_d):
                    break

    def _on_paths_dropped(self, paths: list[str]) -> None:
        audio_files: list[str] = []
        for p in paths:
            path_obj = Path(p)
            if path_obj.is_dir():
                audio_files.extend(scan_audio_files(str(path_obj)))
            elif path_obj.is_file() and path_obj.suffix.lower() in SUPPORTED_EXTENSIONS:
                audio_files.append(str(path_obj))

        if not audio_files:
            return

        out_d = self._get_effective_output_dir()
        existing_files = self.queue_manager.tracked_input_files()
        for f in audio_files:
            if f in existing_files:
                continue
            if not self._enqueue_file_async(f, out_d):
                break
            existing_files.add(f)

    def _get_effective_output_dir(self) -> str:
        if self.settings.output_folder and Path(self.settings.output_folder).exists():
            return self.settings.output_folder
        if self.settings.input_folder and Path(self.settings.input_folder).exists():
            return str(Path(self.settings.input_folder) / "separated")
        return str(Path.home() / "Music" / "separated")

    def _scan_folder_into_queue(self, folder_path: str, clear_existing: bool) -> None:
        files = scan_audio_files(folder_path)
        if not files:
            return

        if clear_existing:
            self.queue_manager.clear_jobs()
            self.queue_panel.clear_all()

        existing_files = self.queue_manager.tracked_input_files()
        out_d = self._get_effective_output_dir()
        effective_out_path = Path(out_d).resolve()

        for f in files:
            file_path = Path(f).resolve()
            try:
                if file_path.is_relative_to(effective_out_path):
                    continue
            except (ValueError, AttributeError):
                pass

            if f in existing_files:
                continue

            if not self._enqueue_file_async(f, out_d):
                break
            existing_files.add(f)

    def _show_help(self) -> None:
        dlg = HelpDialog(self)
        self.wait_window(dlg)

    def _start_stop_toggle(self) -> None:
        t = get_translations()
        if self.queue_manager.is_running:
            self.queue_manager.cancel_all()
            self._update_start_button()
            self.progress_bar.stop()
            self.status_var.set(t.queue.ready)
            return

        # Check if queue has jobs
        pending_jobs = [j for j in self.queue_manager.jobs if j.status == JobStatus.PENDING]
        if not pending_jobs and not self.queue_manager.has_pending_preparations():
            # If queue has no pending jobs (empty or all finished), re-scan input folder
            if self.settings.input_folder and Path(self.settings.input_folder).is_dir():
                self._scan_folder_into_queue(self.settings.input_folder, clear_existing=True)
                pending_jobs = [j for j in self.queue_manager.jobs if j.status == JobStatus.PENDING]

            if not pending_jobs and not self.queue_manager.has_pending_preparations():
                _ = messagebox.showinfo(t.queue.frame_title, t.queue.empty_hint)
                return

        if not self.settings.output_folder:
            _ = messagebox.showwarning(t.folders.frame_title, t.queue.err_no_output_folder)
            return

        self._update_start_button()
        self.progress_bar.start(15)
        self.status_var.set(t.status.processing)
        self.queue_manager.start_processing()

    def _update_start_button(self) -> None:
        t = get_translations()
        if self.queue_manager.is_running:
            _ = self.btn_start.config(text=f"⏹ {t.queue.stop}", style="Red.TButton")
        else:
            _ = self.btn_start.config(text=f"▶ {t.queue.start_transform}", style="Accent.TButton")
            self.progress_bar.stop()

    def _on_job_updated(self, job: Job) -> None:
        self.queue_panel.update_job(job)
        self._update_start_button()
        if job.status == JobStatus.FINISHED:
            self._schedule_installed_status_refresh()
        if not self.queue_manager.is_running:
            t = get_translations()
            self.status_var.set(t.queue.ready)

    def _show_mixer_panel(self, show: bool) -> None:
        mixer = getattr(self, "mixer_panel", None)
        if mixer is None:
            return
        if show and not self._mixer_visible:
            mixer.pack(side="bottom", fill="x", before=self.queue_panel, pady=(4, 0))
            self._mixer_visible = True
        elif not show and self._mixer_visible:
            mixer.pack_forget()
            self._mixer_visible = False

    def _toggle_mixer_panel(self) -> None:
        self._show_mixer_panel(not getattr(self, "_mixer_visible", False))

    def _on_mixer_settings_changed(self, master_vol: float, level_match: bool) -> None:
        self.settings.preview_master_volume = max(0.0, min(1.0, float(master_vol)))
        self.settings.preview_level_match = bool(level_match)
        self.settings_manager.save()

    def _open_job_in_mixer(self, job: Job) -> None:
        meta = self.model_manager.get_model(job.model_id)
        try:
            req = build_session_from_job(job, model_display_name=meta.name if meta else job.model_id)
        except Exception as exc:
            t = get_translations().preview
            _ = messagebox.showerror(t.err_title, str(exc), parent=self)
            return
        self._show_mixer_panel(True)
        self.mixer_panel.load_session(req, default_save_dir=job.output_dir)

    def _open_manifest_in_mixer(self, manifest_path: Path, original_file: Path | None = None) -> None:
        try:
            req = build_session_from_manifest(manifest_path, original_override=original_file)
        except Exception as exc:
            t = get_translations().preview
            _ = messagebox.showerror(t.err_title, str(exc), parent=self)
            return
        self._show_mixer_panel(True)
        self.mixer_panel.load_session(req, default_save_dir=str(manifest_path.parent))

    def _open_session_in_mixer(self, req: MixerSessionRequest, save_dir: str | None = None) -> None:
        _ = cast(Any, self.workspace_tabs).select(self.separate_tab)
        self._show_mixer_panel(True)
        self.mixer_panel.load_session(req, default_save_dir=save_dir or "")

    def _analyze_job_in_lab(self, job: Job) -> None:
        target_path = Path(job.input_file)
        if job.result is not None:
            files = (*job.result.created_files, *job.result.existing_files)
            if files:
                cand = Path(files[0].path)
                if cand.is_file():
                    target_path = cand
        _ = cast(Any, self.workspace_tabs).select(self.lab_tab)
        self.lab_panel.load_and_analyze_file(target_path)

    def destroy(self) -> None:
        with self._status_refresh_lock:
            self._closing = True
        lab = getattr(self, "lab_panel", None)
        if lab is not None:
            lab.close()
        mixer = getattr(self, "mixer_panel", None)
        if mixer is not None:
            mixer.shutdown()
        self.player_client.stop()
        self.queue_manager.stop()
        super().destroy()
