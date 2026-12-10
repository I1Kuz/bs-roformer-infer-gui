import os
import queue
import sys
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, final

from app.core.i18n import ModelDialogTranslations, get_translations
from app.gui.styles import (
    COLOR_BG_DARK,
    COLOR_STATUS_DANGER,
    COLOR_STATUS_SUCCESS,
    COLOR_STATUS_WARNING,
    COLOR_TEXT_MUTED,
)
from app.gui.utils import apply_dark_titlebar
from app.inference.artifacts import ArtifactError, IntegrityReport, IntegrityStatus
from app.models.contracts import BackendState, DeviceCompatibility, ModelSource, WeightsState
from app.models.download_queue import DownloadEvent, DownloadQueue
from app.models.local_store import LocalImportError, LocalStoragePolicy, find_sibling_config
from app.models.manager import ConfigMatch, ModelHubInfo, ModelManager, ModelMetadata
from app.storage.settings import MIRROR_SETTING_CHOICES, SettingsManager

_LOCAL_ARCHITECTURES: tuple[str, ...] = (
    "mel_band_roformer",
    "bs_roformer",
    "mdx23c",
    "scnet",
    "bandit_v2",
    "bandit",
    "vr",
)

_SORT_COLUMNS: tuple[str, ...] = ("Fav", "Name", "Arch", "Category", "Stems", "Size", "Installed")


def _format_size(size_bytes: int) -> str:
    if size_bytes <= 0:
        return "-"
    kb = size_bytes / 1024
    if kb < 1024:
        return f"{max(1, round(kb))} KB"
    mb = kb / 1024
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    return f"{mb:.0f} MB"


def task_label(mt: ModelDialogTranslations, task: str) -> str:
    return str(getattr(mt, f"task_{task}", task))


def format_integrity_report(mt: ModelDialogTranslations, name: str, report: IntegrityReport) -> str:
    details = "\n".join(
        f"• {c.filename} [{c.role}]: {c.status}" + (f" — {c.detail}" if c.detail else "")
        for c in report.checks
        if c.status != "ok"
    )
    if report.status == IntegrityStatus.OK:
        return mt.verify_ok_fmt.format(name=name)
    if report.status == IntegrityStatus.UNVERIFIABLE:
        return mt.verify_unverifiable_fmt.format(name=name, details=details)
    if report.status == IntegrityStatus.CORRUPTED:
        return mt.verify_corrupted_fmt.format(name=name, details=details)
    if report.status == IntegrityStatus.PARTIAL:
        return mt.verify_partial_fmt.format(name=name, details=details)
    return mt.verify_missing_fmt.format(name=name)


@final
class LocalModelImportDialog(tk.Toplevel):
    """Modal dialog for importing a local user checkpoint + YAML config with strict safety checks."""

    def __init__(self, parent: tk.Toplevel, model_manager: ModelManager, *, offline_mode: bool = False) -> None:
        super().__init__(parent)
        self.withdraw()
        t = get_translations()
        lt = t.local_import
        self.title(lt.title)
        self.model_manager: ModelManager = model_manager
        self.imported_model_id: str | None = None
        self._offline_mode: bool = offline_mode
        self._match_cancel: threading.Event | None = None
        self._match_events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._closing: bool = False

        parent.update_idletasks()
        pw = max(500, parent.winfo_width())
        ph = max(360, parent.winfo_height())
        width, height = 600, 360
        x = max(0, parent.winfo_x() + (pw - width) // 2)
        y = max(0, parent.winfo_y() + (ph - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.resizable(False, False)
        self.transient(parent)
        _ = self.grab_set()
        apply_dark_titlebar(self)
        _ = self.configure(bg=COLOR_BG_DARK)

        frame = ttk.Frame(self, padding=14)
        frame.pack(fill="both", expand=True)
        _ = frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text=lt.model_name).grid(row=0, column=0, sticky="w", pady=5)
        self.name_var = tk.StringVar(value="")
        ttk.Entry(frame, textvariable=self.name_var).grid(row=0, column=1, columnspan=2, sticky="ew", padx=6, pady=5)

        ttk.Label(frame, text=lt.architecture).grid(row=1, column=0, sticky="w", pady=5)
        self.arch_var = tk.StringVar(value=_LOCAL_ARCHITECTURES[0])
        ttk.Combobox(
            frame,
            textvariable=self.arch_var,
            state="readonly",
            values=list(_LOCAL_ARCHITECTURES),
        ).grid(row=1, column=1, columnspan=2, sticky="ew", padx=6, pady=5)

        ttk.Label(frame, text=lt.weights_file).grid(row=2, column=0, sticky="w", pady=5)
        self.weights_var = tk.StringVar(value="")
        ttk.Entry(frame, textvariable=self.weights_var).grid(row=2, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(frame, text=lt.browse, command=self._browse_weights).grid(row=2, column=2, sticky="e", pady=5)

        ttk.Label(frame, text=lt.config_file).grid(row=3, column=0, sticky="w", pady=5)
        self.config_var = tk.StringVar(value="")
        ttk.Entry(frame, textvariable=self.config_var).grid(row=3, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(frame, text=lt.browse, command=self._browse_config).grid(row=3, column=2, sticky="e", pady=5)

        self.btn_match: ttk.Button = ttk.Button(
            frame, text=lt.btn_match_config, style="Compact.TButton", command=self._on_match_config
        )
        self.btn_match.grid(row=4, column=1, sticky="w", padx=6, pady=(0, 4))
        self.match_status_var = tk.StringVar(value="")
        ttk.Label(frame, textvariable=self.match_status_var, foreground=COLOR_TEXT_MUTED, wraplength=540).grid(
            row=5, column=0, columnspan=3, sticky="w"
        )

        ttk.Label(frame, text=lt.storage_policy).grid(row=6, column=0, sticky="w", pady=5)
        self.policy_var = tk.StringVar(value="copy")
        policy_frame = ttk.Frame(frame)
        policy_frame.grid(row=6, column=1, columnspan=2, sticky="w", padx=6, pady=5)
        ttk.Radiobutton(policy_frame, text=lt.policy_copy, variable=self.policy_var, value="copy").pack(
            side="left", padx=(0, 12)
        )
        ttk.Radiobutton(
            policy_frame, text=lt.policy_reference, variable=self.policy_var, value="reference"
        ).pack(side="left")

        note = ttk.Label(
            frame,
            text=lt.security_note,
            font=("TkDefaultFont", 8),
        )
        note.grid(row=7, column=0, columnspan=3, sticky="w", pady=(8, 10))

        btns = ttk.Frame(frame)
        btns.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self.btn_import: ttk.Button = ttk.Button(
            btns, text=lt.btn_import, style="Action.TButton", command=self._on_import
        )
        self.btn_import.pack(side="right", padx=(6, 0))
        ttk.Button(btns, text=lt.btn_cancel, style="Action.TButton", command=self.destroy).pack(side="right")

        self.protocol("WM_DELETE_WINDOW", self.destroy)
        _ = self.after(50, self._poll_match_events)
        self.deiconify()

    def destroy(self) -> None:
        self._closing = True
        if self._match_cancel is not None:
            self._match_cancel.set()
        super().destroy()

    def apply_weights_path(self, path: str) -> None:
        """Sets the weights path, default name, and auto-fills a sibling YAML config when the field is empty."""
        lt = get_translations().local_import
        self.weights_var.set(path)
        if not self.name_var.get().strip():
            self.name_var.set(Path(path).stem)
        if not self.config_var.get().strip():
            sibling = find_sibling_config(Path(path))
            if sibling is not None:
                self.config_var.set(str(sibling))
                self.match_status_var.set(lt.config_autofilled_fmt.format(name=sibling.name))

    def _browse_weights(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Select Model Weights",
            filetypes=[("Checkpoints", "*.safetensors *.ckpt *.pth *.pt *.th"), ("All Files", "*.*")],
        )
        if path:
            self.apply_weights_path(path)

    def _browse_config(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Select YAML Config",
            filetypes=[("YAML Config", "*.yaml *.yml *.json"), ("All Files", "*.*")],
        )
        if path:
            self.config_var.set(path)

    def _on_match_config(self) -> None:
        lt = get_translations().local_import
        if self._offline_mode:
            self.match_status_var.set(lt.match_offline)
            return
        w_str = self.weights_var.get().strip()
        if not w_str or not Path(w_str).is_file():
            self.match_status_var.set(lt.match_need_weights)
            return
        arch = self.arch_var.get().strip()
        cancel = threading.Event()
        self._match_cancel = cancel
        _ = self.btn_match.config(state="disabled")
        _ = self.btn_import.config(state="disabled")

        def _progress(idx: int, total: int, name: str) -> None:
            self._match_events.put(("progress", (idx, total, name)))

        def _worker() -> None:
            try:
                match = self.model_manager.match_pymss_config(
                    arch, Path(w_str), cancel_event=cancel, progress_cb=_progress
                )
                self._match_events.put(("done", match))
            except Exception as exc:
                self._match_events.put(("error", str(exc)))

        threading.Thread(target=_worker, name="hub-config-match", daemon=True).start()

    def _poll_match_events(self) -> None:
        if self._closing or not self.winfo_exists():
            return
        lt = get_translations().local_import
        while True:
            try:
                kind, data = self._match_events.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                idx, total, name = data
                self.match_status_var.set(lt.match_running_fmt.format(index=idx + 1, total=total, name=name))
                continue
            _ = self.btn_match.config(state="normal")
            _ = self.btn_import.config(state="normal")
            self._match_cancel = None
            if kind == "done":
                match: ConfigMatch | None = data
                if match is None:
                    self.match_status_var.set(lt.match_none)
                else:
                    self.config_var.set(str(match.config_path))
                    self.match_status_var.set(lt.match_found_fmt.format(name=match.source_model_name))
            else:
                self.match_status_var.set(str(data))
        _ = self.after(80, self._poll_match_events)

    def _on_import(self) -> None:
        lt = get_translations().local_import
        w_str = self.weights_var.get().strip()
        c_str = self.config_var.get().strip()
        arch = self.arch_var.get().strip()
        name = self.name_var.get().strip()
        policy: LocalStoragePolicy = "reference" if self.policy_var.get() == "reference" else "copy"

        if not w_str:
            _ = messagebox.showwarning(lt.title, lt.err_no_weights, parent=self)
            return

        try:
            spec = self.model_manager.import_local_model(
                name=name or Path(w_str).stem,
                architecture=arch,
                weights_path=Path(w_str),
                config_path=Path(c_str) if c_str else None,
                storage_policy=policy,
            )
            self.imported_model_id = spec.id
            self.destroy()
        except LocalImportError as exc:
            _ = messagebox.showerror(
                lt.err_rejected_title,
                f"[{exc.code}]\n{exc.message}",
                parent=self,
            )
        except Exception as exc:
            _ = messagebox.showerror(lt.err_failed_title, str(exc), parent=self)


@final
class EditLocalModelDialog(tk.Toplevel):
    """Edits a local model's display name/description (overlay only; no re-import, spec_digest unchanged)."""

    def __init__(self, parent: tk.Toplevel, model_manager: ModelManager, model_id: str) -> None:
        super().__init__(parent)
        self.withdraw()
        mt = get_translations().model_dialog
        self.title(mt.edit_local_title)
        self.model_manager: ModelManager = model_manager
        self.model_id: str = model_id
        self.saved: bool = False
        meta = model_manager.get_model(model_id)

        self.transient(parent)
        _ = self.grab_set()
        apply_dark_titlebar(self)
        _ = self.configure(bg=COLOR_BG_DARK)
        frame = ttk.Frame(self, padding=14)
        frame.pack(fill="both", expand=True)
        _ = frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text=mt.edit_name_label).grid(row=0, column=0, sticky="w", pady=5)
        self.name_var = tk.StringVar(value=meta.name if meta else "")
        ttk.Entry(frame, textvariable=self.name_var, width=48).grid(row=0, column=1, sticky="ew", padx=6, pady=5)
        ttk.Label(frame, text=mt.edit_description_label).grid(row=1, column=0, sticky="nw", pady=5)
        self.desc_text: tk.Text = tk.Text(frame, height=5, width=48, wrap="word")
        self.desc_text.grid(row=1, column=1, sticky="ew", padx=6, pady=5)
        if meta is not None and meta.description:
            self.desc_text.insert("1.0", meta.description)

        btns = ttk.Frame(frame)
        btns.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Button(btns, text=mt.btn_save, style="Action.TButton", command=self._on_save).pack(side="right", padx=(6, 0))
        ttk.Button(btns, text=mt.btn_cancel, style="Action.TButton", command=self.destroy).pack(side="right")
        self.deiconify()

    def save(self, name: str, description: str) -> bool:
        self.saved = self.model_manager.update_local_model_details(
            self.model_id, display_name=name, description=description
        )
        return self.saved

    def _on_save(self) -> None:
        _ = self.save(self.name_var.get(), self.desc_text.get("1.0", "end"))
        self.destroy()


@final
class ModelSelectorDialog(tk.Toplevel):
    def __init__(
        self,
        parent: tk.Tk | tk.Toplevel,
        model_manager: ModelManager,
        current_model_id: str,
        *,
        cuda_available: bool = False,
        vram_gb: float = 0.0,
        vram_limit_gb: float = 0.0,
        offline_mode: bool = False,
        settings_manager: SettingsManager | None = None,
        busy_model_ids: Callable[[], set[str]] | None = None,
        on_models_changed: Callable[[], None] | None = None,
        on_benchmark: Callable[[tk.Toplevel, list[str]], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.withdraw()
        t = get_translations()
        mt = t.model_dialog
        self.title(mt.title)

        parent.update_idletasks()
        pw = max(780, parent.winfo_width())
        ph = max(560, parent.winfo_height())
        width = min(1180, max(900, int(pw * 0.94)))
        height = min(780, max(580, int(ph * 0.88)))
        x = max(0, parent.winfo_x() + (pw - width) // 2)
        y = max(0, parent.winfo_y() + (ph - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(min(780, width), min(500, height))

        self.transient(parent)
        _ = self.grab_set()

        apply_dark_titlebar(self)
        _ = self.configure(bg=COLOR_BG_DARK)

        self.model_manager: ModelManager = model_manager
        self.selected_model_id: str = current_model_id
        self.selected_preset_id: str | None = None
        self._highlight_model_id: str | None = None
        self.active_model_removed: bool = False
        self._cuda_available: bool = cuda_available
        self._vram_gb: float = vram_gb
        self._vram_limit_gb: float = vram_limit_gb
        self._offline_mode: bool = offline_mode
        self._settings_manager: SettingsManager | None = settings_manager
        self._busy_model_ids: Callable[[], set[str]] | None = busy_model_ids
        self._on_models_changed: Callable[[], None] | None = on_models_changed
        self._on_benchmark: Callable[[tk.Toplevel, list[str]], None] | None = on_benchmark
        self._session_favorites: set[str] = set()

        self._hub_events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._closing: bool = False
        self._ui_download_active: str | None = None
        self._ui_download_busy: bool = False
        self._download_queue: DownloadQueue = DownloadQueue(
            model_manager, lambda ev: self._hub_events.put(("download", ev))
        )
        self._verify_cancel: threading.Event | None = None
        self._verifying_model_id: str | None = None
        self.last_integrity_report: IntegrityReport | None = None
        self._sort_column: str | None = None
        self._sort_desc: bool = False
        self._preset_ids: list[str] = []
        self.protocol("WM_DELETE_WINDOW", self.destroy)

        lbl = ttk.Label(self, text=mt.title, font=("-size", 12, "-weight", "bold"))
        lbl.pack(pady=(10, 6))

        # Row 1: search + category + architecture + quick toggles
        filter_frame = ttk.Frame(self)
        filter_frame.pack(fill="x", padx=10, pady=(0, 4))

        ttk.Label(filter_frame, text=mt.search_label).pack(side="left", padx=(0, 6))
        self.search_var = tk.StringVar(value="")
        search_entry = ttk.Entry(filter_frame, textvariable=self.search_var, width=22)
        search_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        _ = self.search_var.trace_add("write", self._on_search_changed)

        ttk.Label(filter_frame, text=f"{mt.col_category}:").pack(side="left", padx=(0, 6))
        self.category_var = tk.StringVar(value=mt.category_all)
        self.cat_combo: ttk.Combobox = ttk.Combobox(
            filter_frame,
            textvariable=self.category_var,
            state="readonly",
            values=self._build_category_values(),
            width=16,
        )
        self.cat_combo.pack(side="left", padx=(0, 10))
        _ = self.cat_combo.bind("<<ComboboxSelected>>", lambda _: self._populate())

        ttk.Label(filter_frame, text=mt.arch_label).pack(side="left", padx=(0, 6))
        self.arch_var = tk.StringVar(value=mt.category_all)
        self.arch_combo: ttk.Combobox = ttk.Combobox(
            filter_frame,
            textvariable=self.arch_var,
            state="readonly",
            values=self._build_arch_values(),
            width=16,
        )
        self.arch_combo.pack(side="left", padx=(0, 10))
        _ = self.arch_combo.bind("<<ComboboxSelected>>", lambda _: self._populate())

        self.only_installed_var = tk.BooleanVar(value=False)
        self.chk_only_installed = ttk.Checkbutton(
            filter_frame, text=mt.only_installed, variable=self.only_installed_var, command=self._populate
        )
        self.chk_only_installed.pack(side="left", padx=(0, 8))
        self.only_recommended_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            filter_frame, text=mt.only_recommended, variable=self.only_recommended_var, command=self._populate
        ).pack(side="left", padx=(0, 8))
        self.only_favorites_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            filter_frame, text=mt.only_favorites, variable=self.only_favorites_var, command=self._populate
        ).pack(side="left")

        # Row 2: cache maintenance + mirror
        cache_frame = ttk.Frame(self)
        cache_frame.pack(fill="x", padx=10, pady=(0, 6))
        self.cache_lbl_var = tk.StringVar(value="")
        ttk.Label(cache_frame, textvariable=self.cache_lbl_var, foreground=COLOR_TEXT_MUTED).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(cache_frame, text=mt.btn_open_cache, style="Compact.TButton", command=self._on_open_cache).pack(
            side="left", padx=(0, 6)
        )
        self.btn_clean_partials: ttk.Button = ttk.Button(
            cache_frame, text=mt.btn_clean_partials, style="Compact.TButton", command=self._on_clean_partials
        )
        self.btn_clean_partials.pack(side="left", padx=(0, 6))
        self.btn_clean_orphans: ttk.Button = ttk.Button(
            cache_frame, text=mt.btn_clean_orphans, style="Compact.TButton", command=self._on_clean_orphans
        )
        self.btn_clean_orphans.pack(side="left", padx=(0, 6))

        mirror_values = [mt.mirror_auto, "HuggingFace", "ModelScope"]
        current_mirror = settings_manager.settings.download_mirror if settings_manager is not None else "auto"
        mirror_idx = MIRROR_SETTING_CHOICES.index(current_mirror) if current_mirror in MIRROR_SETTING_CHOICES else 0
        self.mirror_var = tk.StringVar(value=mirror_values[mirror_idx])
        self.mirror_combo: ttk.Combobox = ttk.Combobox(
            cache_frame, textvariable=self.mirror_var, state="readonly", values=mirror_values, width=13
        )
        self.mirror_combo.pack(side="right")
        ttk.Label(cache_frame, text=mt.mirror_label).pack(side="right", padx=(10, 6))
        _ = self.mirror_combo.bind("<<ComboboxSelected>>", lambda _: self._on_mirror_changed())
        model_manager.set_mirror_preference(MIRROR_SETTING_CHOICES[mirror_idx])

        # Model table
        tree_frame = ttk.Frame(self)
        tree_frame.pack(fill="both", expand=True, padx=10, pady=4)

        self.tree: ttk.Treeview = ttk.Treeview(
            tree_frame,
            columns=_SORT_COLUMNS,
            show="headings",
            selectmode="extended",
        )
        self._heading_text: dict[str, str] = {
            "Fav": mt.col_fav,
            "Name": mt.col_name,
            "Arch": mt.col_arch,
            "Category": mt.col_category,
            "Stems": mt.col_stems,
            "Size": mt.col_size,
            "Installed": mt.col_installed,
        }
        for col in _SORT_COLUMNS:
            self.tree.heading(col, text=self._heading_text[col], command=lambda c=col: self.sort_by(c))

        _ = self.tree.column("Fav", stretch=False, width=32, minwidth=28, anchor="center")
        _ = self.tree.column("Name", stretch=True, minwidth=220)
        _ = self.tree.column("Arch", stretch=False, width=130, minwidth=100)
        _ = self.tree.column("Category", stretch=False, width=130, minwidth=100)
        _ = self.tree.column("Stems", stretch=False, width=135, minwidth=100)
        _ = self.tree.column("Size", stretch=False, width=75, minwidth=65, anchor="e")
        _ = self.tree.column("Installed", stretch=False, width=135, minwidth=110)

        def _scroll_tree(*args: str) -> None:
            _ = self.tree.tk.call(str(self.tree), "yview", *args)

        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=_scroll_tree)
        _ = self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        _ = self.tree.bind("<Double-1>", self._on_tree_double_click)
        _ = self.tree.bind("<<TreeviewSelect>>", lambda _: self._update_hub_panel())

        # Details panel
        details_frame = ttk.LabelFrame(self, text=mt.details_title, padding=8)
        details_frame.pack(fill="x", padx=10, pady=(4, 4))
        _ = details_frame.columnconfigure(0, weight=1)

        self.detail_title_var = tk.StringVar(value=mt.details_none)
        ttk.Label(details_frame, textvariable=self.detail_title_var, font=("-size", 10, "-weight", "bold")).grid(
            row=0, column=0, sticky="w"
        )
        self.detail_device_var = tk.StringVar(value="")
        self.detail_device_lbl = ttk.Label(details_frame, textvariable=self.detail_device_var)
        self.detail_device_lbl.grid(row=0, column=1, sticky="e", padx=(10, 0))

        self.detail_meta_var = tk.StringVar(value="")
        ttk.Label(details_frame, textvariable=self.detail_meta_var, foreground=COLOR_TEXT_MUTED, wraplength=640).grid(
            row=1, column=0, sticky="w", pady=(2, 0)
        )
        self.detail_recommended_var = tk.StringVar(value="")
        ttk.Label(details_frame, textvariable=self.detail_recommended_var, foreground=COLOR_STATUS_SUCCESS).grid(
            row=1, column=1, sticky="e", padx=(10, 0), pady=(2, 0)
        )

        self.detail_stems_var = tk.StringVar(value="")
        ttk.Label(details_frame, textvariable=self.detail_stems_var, wraplength=640).grid(
            row=2, column=0, sticky="w", pady=(2, 0)
        )
        preset_row = ttk.Frame(details_frame)
        preset_row.grid(row=2, column=1, sticky="e", padx=(10, 0), pady=(2, 0))
        ttk.Label(preset_row, text=mt.preset_label).pack(side="left", padx=(0, 4))
        self.preset_var = tk.StringVar(value="")
        self.preset_combo: ttk.Combobox = ttk.Combobox(
            preset_row, textvariable=self.preset_var, state="disabled", values=[], width=16
        )
        self.preset_combo.pack(side="left")
        self.detail_presets_var = tk.StringVar(value="")

        self.detail_vram_var = tk.StringVar(value="")
        self.detail_vram_lbl = ttk.Label(details_frame, textvariable=self.detail_vram_var, wraplength=900)
        self.detail_vram_lbl.grid(row=3, column=0, columnspan=2, sticky="w", pady=(2, 0))

        self.detail_storage_var = tk.StringVar(value="")
        self.detail_storage_lbl = ttk.Label(details_frame, textvariable=self.detail_storage_var)
        self.detail_storage_lbl.grid(row=4, column=0, sticky="w", pady=(2, 0))
        self.detail_backend_var = tk.StringVar(value="")
        self.detail_backend_lbl = ttk.Label(details_frame, textvariable=self.detail_backend_var)
        self.detail_backend_lbl.grid(row=4, column=1, sticky="e", padx=(10, 0), pady=(2, 0))

        dl_row = ttk.Frame(details_frame)
        dl_row.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        _ = dl_row.columnconfigure(0, weight=1)
        self.download_pb = ttk.Progressbar(dl_row, mode="determinate", maximum=100, value=0)
        self.download_pb.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.download_status_var = tk.StringVar(value="")
        ttk.Label(dl_row, textvariable=self.download_status_var, width=56, anchor="e").grid(row=0, column=1, sticky="e")
        self.queue_status_var = tk.StringVar(value="")
        ttk.Label(dl_row, textvariable=self.queue_status_var, foreground=COLOR_TEXT_MUTED).grid(
            row=1, column=0, columnspan=2, sticky="w"
        )

        # Bottom buttons
        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill="x", padx=10, pady=8)

        ttk.Button(btn_frame, text=mt.btn_import_local, style="Compact.TButton", command=self._on_import_local).pack(
            side="left", padx=(0, 6)
        )
        self.btn_edit_local: ttk.Button = ttk.Button(
            btn_frame, text=mt.btn_edit_local, style="Compact.TButton", command=self._on_edit_local, state="disabled"
        )
        self.btn_edit_local.pack(side="left", padx=(0, 6))
        self.btn_remove: ttk.Button = ttk.Button(
            btn_frame, text=mt.btn_remove_local, style="Compact.TButton", command=self._on_remove_local, state="disabled"
        )
        self.btn_remove.pack(side="left", padx=(0, 10))

        self.btn_favorite: ttk.Button = ttk.Button(
            btn_frame, text=mt.btn_favorite, style="Compact.TButton", command=self._on_toggle_favorite, state="disabled"
        )
        self.btn_favorite.pack(side="left", padx=(0, 10))

        self.btn_download: ttk.Button = ttk.Button(
            btn_frame, text=mt.btn_download, style="Compact.TButton", command=self._on_download, state="disabled"
        )
        self.btn_download.pack(side="left", padx=(0, 6))
        self.btn_cancel_download: ttk.Button = ttk.Button(
            btn_frame,
            text=mt.btn_cancel_download,
            style="Compact.TButton",
            command=self._on_cancel_download,
            state="disabled",
        )
        self.btn_cancel_download.pack(side="left", padx=(0, 6))
        self.btn_verify: ttk.Button = ttk.Button(
            btn_frame, text=mt.btn_verify, style="Compact.TButton", command=self._on_verify, state="disabled"
        )
        self.btn_verify.pack(side="left", padx=(0, 6))
        self.btn_benchmark: ttk.Button = ttk.Button(
            btn_frame, text=mt.btn_benchmark, style="Compact.TButton", command=self._on_benchmark_clicked, state="disabled"
        )
        if on_benchmark is not None:
            self.btn_benchmark.pack(side="left", padx=(0, 6))
        self.btn_delete_cache: ttk.Button = ttk.Button(
            btn_frame, text=mt.btn_delete_cache, style="Compact.TButton", command=self._on_delete_cache, state="disabled"
        )
        self.btn_delete_cache.pack(side="left")

        ttk.Button(btn_frame, text=mt.btn_select, command=self._on_select, style="Action.TButton").pack(
            side="right", padx=(5, 0)
        )
        ttk.Button(btn_frame, text=mt.btn_cancel, command=self.destroy, style="Action.TButton").pack(side="right")

        self._refresh_cache_summary()
        self._populate()
        _ = self.after(40, self._poll_hub_events)
        self.deiconify()

    # ----------------------------------------------------------------- state helpers

    @property
    def _downloading_model_id(self) -> str | None:
        """Model shown as downloading; stays set until the UI processed the queue's final 'idle' event."""
        if not self._ui_download_busy:
            return None
        return self._ui_download_active or next(iter(self._download_queue.pending()), None) or ""

    def _favorites(self) -> set[str]:
        if self._settings_manager is not None:
            return set(self._settings_manager.settings.favorite_models)
        return self._session_favorites

    def _busy_ids(self) -> set[str]:
        if self._busy_model_ids is None:
            return set()
        try:
            busy = self._busy_model_ids()
        except Exception:
            return set()
        return {self.model_manager.resolve_model_id(mid) for mid in busy}

    def _poll_hub_events(self) -> None:
        if self._closing or not self.winfo_exists():
            return
        while True:
            try:
                kind, data = self._hub_events.get_nowait()
            except queue.Empty:
                break
            if kind == "download":
                self._handle_download_event(data)
            elif kind == "verify_progress":
                name, pct, detail = data
                self._apply_progress(get_translations().model_dialog.status_verifying_fmt.format(name=name, detail=detail), pct)
            elif kind == "verify_done":
                mid, name, report, err = data
                self._on_verify_finished(mid, name, report, err)
        if not self._closing and self.winfo_exists():
            _ = self.after(40, self._poll_hub_events)

    def destroy(self) -> None:
        self._closing = True
        # Closing the Hub cancels queued/active downloads (partial bytes of a cancel are discarded by design).
        self._download_queue.close()
        if self._verify_cancel is not None:
            self._verify_cancel.set()
        super().destroy()

    def _refresh_cache_summary(self) -> None:
        t = get_translations()
        total_bytes = self.model_manager.get_managed_cache_bytes()
        size_text = "0 MB" if total_bytes <= 0 else _format_size(total_bytes)
        self.cache_lbl_var.set(t.model_dialog.cache_summary_fmt.format(size=size_text))

    def _format_installed_label(self, m: ModelMetadata) -> str:
        t = get_translations()
        if not m.installed:
            return t.model_dialog.installed_no
        if m.source == ModelSource.LOCAL.value:
            return t.model_dialog.installed_local
        if m.storage_location == "legacy":
            return t.model_dialog.installed_legacy
        return t.model_dialog.installed_yes

    def _build_category_values(self) -> list[str]:
        all_label = get_translations().model_dialog.category_all
        all_models = self.model_manager.get_all_models()
        return [all_label, *sorted({m.category for m in all_models if m.category})]

    def _build_arch_values(self) -> list[str]:
        all_label = get_translations().model_dialog.category_all
        all_models = self.model_manager.get_all_models()
        return [all_label, *sorted({m.architecture for m in all_models if m.architecture})]

    def _on_search_changed(self, *_args: object) -> None:
        self._populate()

    def _matches_filter(self, m: ModelMetadata, query: str, category: str, arch: str, favorites: set[str]) -> bool:
        if self.only_installed_var.get() and not m.installed:
            return False
        if self.only_recommended_var.get() and not m.recommended_tags:
            return False
        if self.only_favorites_var.get() and m.id not in favorites:
            return False
        all_label = get_translations().model_dialog.category_all
        if category not in ("All", all_label) and m.category != category:
            return False
        if arch not in ("All", all_label, "") and m.architecture != arch:
            return False
        if not query:
            return True
        hay = f"{m.name} {m.id} {m.architecture} {m.category} {' '.join(m.stems)} {m.author}".lower()
        return query in hay

    def _sort_key(self, col: str, favorites: set[str]) -> Callable[[ModelMetadata], Any]:
        if col == "Fav":
            return lambda m: (m.id not in favorites, m.name.lower())
        if col == "Name":
            return lambda m: m.name.lower()
        if col == "Arch":
            return lambda m: (m.architecture, m.name.lower())
        if col == "Category":
            return lambda m: (m.category, m.name.lower())
        if col == "Stems":
            return lambda m: (len(m.stems), m.name.lower())
        if col == "Size":
            return lambda m: (m.size_bytes, m.name.lower())
        return lambda m: (not m.installed, m.name.lower())

    def sort_by(self, column: str) -> None:
        """Header click: sort by column; a second click on the same column reverses the order."""
        if column not in _SORT_COLUMNS:
            return
        if self._sort_column == column:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_column = column
            self._sort_desc = False
        for col in _SORT_COLUMNS:
            arrow = (" ▼" if self._sort_desc else " ▲") if col == column else ""
            self.tree.heading(col, text=f"{self._heading_text[col]}{arrow}")
        self._populate()

    def _populate(self) -> None:
        for existing in self.tree.get_children():
            self.tree.delete(existing)

        query = self.search_var.get().strip().lower()
        cat_filter = self.category_var.get()
        arch_filter = self.arch_var.get()
        target_id = self._highlight_model_id or self.selected_model_id
        resolved_target = self.model_manager.resolve_model_id(target_id)
        favorites = self._favorites()

        all_models = self.model_manager.get_all_models()
        if self._sort_column is None:
            all_models.sort(key=lambda m: (not m.installed, m.source != "builtin", m.category, m.name.lower()))
        else:
            all_models.sort(key=self._sort_key(self._sort_column, favorites), reverse=self._sort_desc)

        for m in all_models:
            if not self._matches_filter(m, query, cat_filter, arch_filter, favorites):
                continue
            installed_str = self._format_installed_label(m)
            stems_str = ", ".join(m.stems[:4]) + ("..." if len(m.stems) > 4 else "")
            iid = self.tree.insert(
                "",
                "end",
                iid=m.id,
                values=(
                    "★" if m.id in favorites else "",
                    m.name,
                    m.architecture or "-",
                    m.category,
                    stems_str,
                    _format_size(m.size_bytes),
                    installed_str,
                ),
            )
            if m.id in (target_id, resolved_target):
                _ = self.tree.selection_set(iid)
                _ = self.tree.see(iid)
        self._update_hub_panel()

    def visible_model_ids(self) -> list[str]:
        return list(self.tree.get_children())

    def refresh_statuses(self) -> None:
        """Updates the Installed column of visible rows after background SHA-256 verification."""
        if not self.winfo_exists():
            return
        for iid in self.tree.get_children():
            m = self.model_manager.get_model(iid)
            if m is None:
                continue
            _ = self.tree.set(iid, "Installed", self._format_installed_label(m))
        self._refresh_cache_summary()
        self._update_hub_panel()

    # ----------------------------------------------------------------- details panel

    def _set_presets(self, info: ModelHubInfo | None) -> None:
        if info is None or not info.spec.presets:
            self._preset_ids = []
            self.preset_combo["values"] = []
            self.preset_var.set("")
            _ = self.preset_combo.config(state="disabled")
            self.detail_presets_var.set("")
            return
        presets = info.spec.presets
        ids = [p.id for p in presets]
        if ids != self._preset_ids:
            self._preset_ids = ids
            self.preset_combo["values"] = [p.label for p in presets]
            default_idx = ids.index("balanced") if "balanced" in ids else 0
            self.preset_var.set(presets[default_idx].label)
        _ = self.preset_combo.config(state="readonly")
        self.detail_presets_var.set(", ".join(p.label for p in presets))

    def current_preset_id(self) -> str | None:
        labels = list(self.preset_combo["values"])
        label = self.preset_var.get()
        if label in labels and len(labels) == len(self._preset_ids):
            return self._preset_ids[labels.index(label)]
        return None

    def _update_hub_panel(self) -> None:
        t = get_translations()
        mt = t.model_dialog
        is_downloading = self._downloading_model_id is not None
        is_verifying = self._verifying_model_id is not None
        favorites = self._favorites()

        selected = self.tree.selection()
        info: ModelHubInfo | None = None
        if selected:
            info = self.model_manager.get_model_hub_info(
                selected[0],
                cuda_available=self._cuda_available,
                vram_gb=self._vram_gb,
                vram_limit_gb=self._vram_limit_gb,
            )

        _ = self.btn_cancel_download.config(state="normal" if is_downloading else "disabled")
        _ = self.btn_clean_partials.config(state="disabled" if is_downloading else "normal")
        _ = self.btn_clean_orphans.config(state="disabled" if is_downloading else "normal")
        pending = len(self._download_queue.pending())
        self.queue_status_var.set(mt.status_queue_fmt.format(count=pending) if pending else "")

        if info is None:
            self.detail_title_var.set(mt.details_none)
            for var in (
                self.detail_device_var,
                self.detail_stems_var,
                self.detail_storage_var,
                self.detail_backend_var,
                self.detail_meta_var,
                self.detail_recommended_var,
                self.detail_vram_var,
            ):
                var.set("")
            self._set_presets(None)
            for btn in (
                self.btn_remove,
                self.btn_edit_local,
                self.btn_download,
                self.btn_delete_cache,
                self.btn_verify,
                self.btn_benchmark,
            ):
                _ = btn.config(state="disabled")
            _ = self.btn_favorite.config(state="disabled")
            return

        spec = info.spec
        meta = info.metadata
        self.detail_title_var.set(f"{meta.name}  [{spec.architecture} / {spec.source.value}]")

        meta_parts: list[str] = []
        if meta.author:
            meta_parts.append(mt.detail_author_fmt.format(author=meta.author))
        if meta.publish_date:
            meta_parts.append(mt.detail_published_fmt.format(date=meta.publish_date))
        if meta.notes:
            meta_parts.append(mt.detail_notes_fmt.format(notes=meta.notes))
        if meta.description:
            meta_parts.append(mt.detail_description_fmt.format(text=meta.description))
        self.detail_meta_var.set("  ·  ".join(meta_parts))
        self.detail_recommended_var.set(
            mt.detail_recommended_fmt.format(tasks=", ".join(task_label(mt, x) for x in meta.recommended_tags))
            if meta.recommended_tags
            else ""
        )

        stems_parts = list(spec.stems)
        stems_parts.extend(f"{d.name} (derived)" for d in spec.derived_outputs)
        self.detail_stems_var.set(mt.detail_stems_fmt.format(stems=", ".join(stems_parts)))
        self._set_presets(info)

        if info.backend_state == BackendState.AVAILABLE:
            self.detail_backend_var.set(mt.detail_backend_ok.format(backend=spec.backend_id))
            _ = self.detail_backend_lbl.config(foreground=COLOR_STATUS_SUCCESS)
        else:
            self.detail_backend_var.set(mt.detail_backend_missing.format(backend=spec.backend_id))
            _ = self.detail_backend_lbl.config(foreground=COLOR_STATUS_DANGER)

        vram = info.vram
        if info.device_compatibility == DeviceCompatibility.COMPATIBLE:
            self.detail_device_var.set(mt.detail_device_cuda)
            _ = self.detail_device_lbl.config(foreground=COLOR_STATUS_SUCCESS)
        elif info.device_compatibility == DeviceCompatibility.CPU_ONLY:
            self.detail_device_var.set(mt.detail_device_cpu_only)
            _ = self.detail_device_lbl.config(foreground=COLOR_TEXT_MUTED)
        elif info.device_compatibility == DeviceCompatibility.INSUFFICIENT_VRAM_WARNING:
            source = mt.vram_source_measured if vram.source == "measured" else mt.vram_source_estimate
            need = vram.required_gb or 0.0
            self.detail_device_var.set(
                mt.detail_device_vram_warn.format(detail=f"{vram.available_gb:.1f} / {need:.1f} GB, {source}")
            )
            _ = self.detail_device_lbl.config(foreground=COLOR_STATUS_WARNING)
        else:
            self.detail_device_var.set(mt.detail_device_incompat.format(detail=info.device_detail or ""))
            _ = self.detail_device_lbl.config(foreground=COLOR_STATUS_DANGER)

        if self._cuda_available and vram.required_gb is not None:
            if vram.source == "measured":
                text = mt.detail_vram_measured_fmt.format(need=vram.required_gb, have=vram.available_gb)
            else:
                text = mt.detail_vram_estimate_fmt.format(need=vram.required_gb, have=vram.available_gb, basis=vram.basis)
            if info.device_compatibility == DeviceCompatibility.INSUFFICIENT_VRAM_WARNING:
                text = f"{text}  {mt.detail_vram_hint}"
                _ = self.detail_vram_lbl.config(foreground=COLOR_STATUS_WARNING)
            else:
                _ = self.detail_vram_lbl.config(foreground=COLOR_TEXT_MUTED)
            self.detail_vram_var.set(text)
        else:
            self.detail_vram_var.set("")

        if info.weights_state == WeightsState.CORRUPTED:
            self.detail_storage_var.set(mt.detail_storage_corrupted)
            _ = self.detail_storage_lbl.config(foreground=COLOR_STATUS_DANGER)
        elif info.weights_state == WeightsState.PARTIAL:
            self.detail_storage_var.set(mt.detail_storage_partial)
            _ = self.detail_storage_lbl.config(foreground=COLOR_STATUS_WARNING)
        elif info.storage_location == "managed":
            self.detail_storage_var.set(mt.detail_storage_managed.format(size=_format_size(info.managed_bytes)))
            _ = self.detail_storage_lbl.config(foreground=COLOR_STATUS_SUCCESS)
        elif info.storage_location == "legacy":
            self.detail_storage_var.set(mt.detail_storage_legacy)
            _ = self.detail_storage_lbl.config(foreground=COLOR_STATUS_SUCCESS)
        elif info.storage_location == "local_copy":
            self.detail_storage_var.set(mt.detail_storage_local_copy.format(size=_format_size(info.managed_bytes)))
            _ = self.detail_storage_lbl.config(foreground=COLOR_STATUS_SUCCESS)
        elif info.storage_location == "local_ref":
            self.detail_storage_var.set(mt.detail_storage_local_ref)
            _ = self.detail_storage_lbl.config(foreground=COLOR_STATUS_SUCCESS)
        else:
            self.detail_storage_var.set(mt.detail_storage_missing)
            _ = self.detail_storage_lbl.config(foreground=COLOR_TEXT_MUTED)

        busy = spec.id in self._busy_ids()
        if busy:
            self.download_status_var.set(mt.status_model_busy)
        is_local = meta.source == ModelSource.LOCAL.value
        _ = self.btn_remove.config(state="normal" if (is_local and not is_downloading and not busy) else "disabled")
        _ = self.btn_edit_local.config(state="normal" if is_local else "disabled")
        _ = self.btn_favorite.config(
            state="normal", text=mt.btn_unfavorite if spec.id in favorites else mt.btn_favorite
        )
        can_download = (
            not self._offline_mode
            and not is_local
            and any(self._is_downloadable(mid) for mid in selected)
        )
        can_delete_cache = not is_downloading and not is_local and info.managed_bytes > 0 and not busy
        has_files = info.weights_state != WeightsState.MISSING or info.storage_location != "none"
        can_verify = not is_verifying and not busy and has_files and not self._download_queue.contains(spec.id)
        _ = self.btn_download.config(state="normal" if can_download else "disabled")
        _ = self.btn_delete_cache.config(state="normal" if can_delete_cache else "disabled")
        _ = self.btn_verify.config(state="normal" if can_verify else "disabled")
        can_benchmark = self._on_benchmark is not None and not is_downloading and not is_verifying
        _ = self.btn_benchmark.config(state="normal" if can_benchmark else "disabled")
        if self._offline_mode and not is_local and info.weights_state != WeightsState.PRESENT and not busy:
            self.download_status_var.set(mt.status_offline_no_download)

    def _on_benchmark_clicked(self) -> None:
        ids = [mid for mid in self.tree.selection() if self.model_manager.get_model_spec(mid) is not None]
        if ids and self._on_benchmark is not None:
            self._on_benchmark(self, ids)

    def _is_downloadable(self, model_id: str) -> bool:
        if self._download_queue.contains(model_id):
            return False
        spec = self.model_manager.get_model_spec(model_id)
        meta = self.model_manager.get_model(model_id)
        if spec is None or meta is None or spec.source == ModelSource.LOCAL:
            return False
        if not any(bool(a.urls) for a in spec.artifacts if a.required):
            return False
        return not meta.installed

    # ----------------------------------------------------------------- actions

    def _on_tree_double_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        if self.tree.identify_column(event.x) == "#1":
            row = self.tree.identify_row(event.y)
            if row:
                _ = self.tree.selection_set(row)
                self._on_toggle_favorite()
            return
        self._on_select()

    def _on_toggle_favorite(self) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        mid = selected[0]
        if self._settings_manager is not None:
            now_fav = self._settings_manager.toggle_favorite(mid)
        else:
            now_fav = mid not in self._session_favorites
            if now_fav:
                self._session_favorites.add(mid)
            else:
                self._session_favorites.discard(mid)
        if self.tree.exists(mid):
            _ = self.tree.set(mid, "Fav", "★" if now_fav else "")
        if self.only_favorites_var.get() and not now_fav:
            self._populate()
        else:
            self._update_hub_panel()

    def _on_mirror_changed(self) -> None:
        values = list(self.mirror_combo["values"])
        label = self.mirror_var.get()
        idx = values.index(label) if label in values else 0
        pref = MIRROR_SETTING_CHOICES[idx]
        self.model_manager.set_mirror_preference(pref)
        if self._settings_manager is not None:
            self._settings_manager.settings.download_mirror = pref
            self._settings_manager.save()

    def _on_open_cache(self) -> None:
        cache_dir = self.model_manager.get_managed_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            _ = os.startfile(cache_dir)  # type: ignore[attr-defined]

    def _apply_progress(self, text: str, pct: float) -> None:
        if self._closing or not self.winfo_exists():
            return
        _ = self.download_pb.configure(value=max(0, min(100, int(pct * 100))))
        self.download_status_var.set(text)

    def _on_download(self) -> None:
        mt = get_translations().model_dialog
        if self._offline_mode:
            self.download_status_var.set(mt.status_offline_no_download)
            return
        ids = [mid for mid in self.tree.selection() if self._is_downloadable(mid)]
        if not ids:
            return
        try:
            added = self._download_queue.enqueue(ids)
        except ArtifactError as exc:
            title = mt.disk_space_err_title if exc.code == "INSUFFICIENT_DISK_SPACE" else mt.download_err_title
            _ = messagebox.showerror(title, exc.message, parent=self)
            return
        if added:
            self._ui_download_busy = True
            first = self.model_manager.get_model(added[0])
            _ = self.download_pb.configure(value=0)
            self.download_status_var.set(
                mt.status_downloading_fmt.format(name=first.name if first else added[0], detail="0%")
            )
        self._update_hub_panel()

    def _handle_download_event(self, ev: DownloadEvent) -> None:
        if self._closing or not self.winfo_exists():
            return
        mt = get_translations().model_dialog
        meta = self.model_manager.get_model(ev.model_id) if ev.model_id else None
        name = meta.name if meta is not None else ev.model_id
        if ev.kind == "started":
            self._ui_download_active = ev.model_id
            self._ui_download_busy = True
            self._apply_progress(mt.status_downloading_fmt.format(name=name, detail="0%"), 0.0)
            self._update_hub_panel()
        elif ev.kind == "progress":
            self._apply_progress(mt.status_downloading_fmt.format(name=name, detail=ev.detail), ev.fraction)
        elif ev.kind == "done":
            self._on_download_finished(ev.model_id, name, cancelled=ev.outcome == "cancelled", err_msg=ev.error)
        elif ev.kind == "idle":
            self._ui_download_active = None
            self._ui_download_busy = False
            self._update_hub_panel()

    def _on_download_finished(
        self,
        model_id: str,
        name: str,
        *,
        cancelled: bool,
        err_msg: str | None,
    ) -> None:
        if self._closing or not self.winfo_exists():
            return
        mt = get_translations().model_dialog
        if self._ui_download_active == model_id:
            self._ui_download_active = None

        if cancelled:
            _ = self.download_pb.configure(value=0)
            self.download_status_var.set(mt.status_download_cancelled)
        elif err_msg is not None:
            _ = self.download_pb.configure(value=0)
            self.download_status_var.set("")
            _ = messagebox.showerror(mt.download_err_title, f"{name}\n\n{err_msg}", parent=self)
        else:
            _ = self.download_pb.configure(value=100)
            self.download_status_var.set(mt.status_download_done_fmt.format(name=name))
            if self.tree.exists(model_id):
                m = self.model_manager.get_model(model_id)
                if m is not None:
                    _ = self.tree.set(model_id, "Installed", self._format_installed_label(m))

        self._refresh_cache_summary()
        self._update_hub_panel()
        if self._on_models_changed is not None:
            self._on_models_changed()

    def _on_cancel_download(self) -> None:
        self._download_queue.cancel_all()

    def _on_verify(self) -> None:
        selected = self.tree.selection()
        if not selected or self._verifying_model_id is not None:
            return
        mid = selected[0]
        if mid in self._busy_ids():
            return
        meta = self.model_manager.get_model(mid)
        name = meta.name if meta else mid
        cancel = threading.Event()
        self._verify_cancel = cancel
        self._verifying_model_id = mid
        _ = self.btn_verify.config(text=get_translations().model_dialog.btn_cancel_verify, command=self._on_cancel_verify)
        _ = self.btn_verify.config(state="normal")

        def _progress(_stage: str, pct: float, detail: str) -> None:
            self._hub_events.put(("verify_progress", (name, pct, detail)))

        def _worker() -> None:
            report: IntegrityReport | None = None
            err: str | None = None
            try:
                report = self.model_manager.verify_model_integrity(mid, progress_cb=_progress, cancel_event=cancel)
            except ArtifactError as exc:
                err = "cancelled" if exc.code == "VERIFY_CANCELLED" else f"[{exc.code}] {exc.message}"
            except Exception as exc:
                err = str(exc)
            if not self._closing:
                self._hub_events.put(("verify_done", (mid, name, report, err)))

        threading.Thread(target=_worker, name="hub-verify", daemon=True).start()

    def _on_cancel_verify(self) -> None:
        if self._verify_cancel is not None:
            self._verify_cancel.set()

    def _on_verify_finished(self, model_id: str, name: str, report: IntegrityReport | None, err: str | None) -> None:
        if self._closing or not self.winfo_exists():
            return
        mt = get_translations().model_dialog
        self._verifying_model_id = None
        self._verify_cancel = None
        _ = self.btn_verify.config(text=mt.btn_verify, command=self._on_verify)
        _ = self.download_pb.configure(value=0)
        if err == "cancelled":
            self.download_status_var.set(mt.verify_cancelled)
        elif err is not None or report is None:
            self.download_status_var.set("")
            _ = messagebox.showerror(mt.verify_err_title, err or "", parent=self)
        else:
            self.last_integrity_report = report
            message = format_integrity_report(mt, name, report)
            self.download_status_var.set(message.splitlines()[0])
            spec = self.model_manager.get_model_spec(model_id)
            damaged = report.status in (IntegrityStatus.CORRUPTED, IntegrityStatus.PARTIAL)
            can_redownload = (
                damaged
                and spec is not None
                and spec.source != ModelSource.LOCAL
                and report.location == "managed"
                and not self._offline_mode
            )
            if can_redownload:
                if messagebox.askyesno(mt.verify_title, f"{message}\n\n{mt.verify_redownload_prompt}", parent=self):
                    self._redownload(model_id)
            elif report.status == IntegrityStatus.OK:
                _ = messagebox.showinfo(mt.verify_title, message, parent=self)
            else:
                _ = messagebox.showwarning(mt.verify_title, message, parent=self)
            if self.tree.exists(model_id):
                m = self.model_manager.get_model(model_id)
                if m is not None:
                    _ = self.tree.set(model_id, "Installed", self._format_installed_label(m))
        self._update_hub_panel()

    def _redownload(self, model_id: str) -> None:
        mt = get_translations().model_dialog
        try:
            _ = self.model_manager.delete_model_cache(model_id)
            added = self._download_queue.enqueue([model_id])
        except ArtifactError as exc:
            _ = messagebox.showerror(mt.download_err_title, exc.message, parent=self)
            return
        if added:
            self._ui_download_busy = True
        if self._on_models_changed is not None:
            self._on_models_changed()

    def _on_clean_partials(self) -> None:
        if self._downloading_model_id is not None:
            return
        mt = get_translations().model_dialog
        before = self.model_manager.get_partial_download_bytes()
        count = self.model_manager.cleanup_partial_downloads()
        freed = max(0, before - self.model_manager.get_partial_download_bytes())
        self.download_status_var.set(mt.clean_partials_done_fmt.format(count=count, size=_format_size(freed) if freed else "0 MB"))
        self.refresh_statuses()

    def _on_clean_orphans(self) -> None:
        if self._downloading_model_id is not None:
            return
        mt = get_translations().model_dialog
        orphans = self.model_manager.find_orphan_caches()
        if not orphans:
            self.download_status_var.set(mt.clean_orphans_none)
            return
        total = sum(o.size_bytes for o in orphans)
        listing = "\n".join(f"• {o.label} ({_format_size(o.size_bytes)})" for o in orphans[:15])
        if len(orphans) > 15:
            listing += f"\n… +{len(orphans) - 15}"
        if not messagebox.askyesno(
            mt.confirm_orphans_title,
            mt.confirm_orphans_body.format(count=len(orphans), size=_format_size(total), items=listing),
            parent=self,
        ):
            return
        freed = self.model_manager.delete_orphan_caches(orphans)
        self.download_status_var.set(mt.clean_orphans_done_fmt.format(size=_format_size(freed) if freed else "0 MB"))
        self._refresh_cache_summary()

    def _on_delete_cache(self) -> None:
        selected = self.tree.selection()
        if not selected or self._downloading_model_id is not None:
            return
        mid = selected[0]
        if mid in self._busy_ids():
            return
        info = self.model_manager.get_model_hub_info(mid)
        if info is None or info.managed_bytes <= 0 or info.spec.source == ModelSource.LOCAL:
            return
        mt = get_translations().model_dialog
        size_str = _format_size(info.managed_bytes)
        if not messagebox.askyesno(
            mt.confirm_delete_title,
            mt.confirm_delete_body.format(name=info.metadata.name, size=size_str),
            parent=self,
        ):
            return
        try:
            freed = self.model_manager.delete_model_cache(mid)
        except Exception as exc:
            _ = messagebox.showerror(mt.delete_err_title, str(exc), parent=self)
            return

        _ = self.download_pb.configure(value=0)
        self.download_status_var.set(mt.status_deleted_fmt.format(name=info.metadata.name, size=_format_size(freed)))
        if self.only_installed_var.get() and not info.metadata.installed:
            self._populate()
        else:
            self.refresh_statuses()
        if self._on_models_changed is not None:
            self._on_models_changed()

    def _on_import_local(self) -> None:
        t = get_translations()
        dlg = LocalModelImportDialog(self, self.model_manager, offline_mode=self._offline_mode)
        self.wait_window(dlg)
        if dlg.imported_model_id:
            # Highlight imported model without committing selected_model_id until user confirms Select
            self._highlight_model_id = dlg.imported_model_id
            self.cat_combo["values"] = self._build_category_values()
            self.arch_combo["values"] = self._build_arch_values()
            self.category_var.set(t.model_dialog.category_all)
            self.arch_var.set(t.model_dialog.category_all)
            self.search_var.set("")
            self._populate()

    def _on_edit_local(self) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        mid = selected[0]
        meta = self.model_manager.get_model(mid)
        if meta is None or meta.source != ModelSource.LOCAL.value:
            return
        dlg = EditLocalModelDialog(self, self.model_manager, mid)
        self.wait_window(dlg)
        if dlg.saved:
            self._populate()
            if self._on_models_changed is not None:
                self._on_models_changed()

    def _on_remove_local(self) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        mid = selected[0]
        meta = self.model_manager.get_model(mid)
        if meta is None or meta.source != "local" or mid in self._busy_ids():
            return
        t = get_translations()
        if not messagebox.askyesno(
            t.model_dialog.confirm_remove_title,
            t.model_dialog.confirm_remove_body.format(name=meta.name),
            parent=self,
        ):
            return
        if self.model_manager.remove_local_model(mid):
            if mid in (self.selected_model_id, self.model_manager.resolve_model_id(self.selected_model_id)):
                self.active_model_removed = True
            if self._highlight_model_id == mid:
                self._highlight_model_id = None
            self.cat_combo["values"] = self._build_category_values()
            if self.category_var.get() not in self.cat_combo["values"]:
                self.category_var.set(t.model_dialog.category_all)
            self.arch_combo["values"] = self._build_arch_values()
            if self.arch_var.get() not in self.arch_combo["values"]:
                self.arch_var.set(t.model_dialog.category_all)
            self._populate()

    def _on_select(self) -> None:
        selected = self.tree.selection()
        if selected:
            self.selected_model_id = selected[0]
            self.selected_preset_id = self.current_preset_id()
            if self._settings_manager is not None:
                self._settings_manager.push_recent(self.selected_model_id)
            self.destroy()
