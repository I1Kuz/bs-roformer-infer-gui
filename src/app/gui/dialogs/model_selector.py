import os
import queue
import sys
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, final

from app.core.i18n import get_translations
from app.gui.styles import (
    COLOR_BG_DARK,
    COLOR_STATUS_DANGER,
    COLOR_STATUS_SUCCESS,
    COLOR_STATUS_WARNING,
    COLOR_TEXT_MUTED,
)
from app.gui.utils import apply_dark_titlebar
from app.inference.artifacts import ArtifactError
from app.models.contracts import BackendState, DeviceCompatibility, ModelSource, WeightsState
from app.models.local_store import LocalImportError, LocalStoragePolicy
from app.models.manager import ModelHubInfo, ModelManager, ModelMetadata

_LOCAL_ARCHITECTURES: tuple[str, ...] = (
    "mel_band_roformer",
    "bs_roformer",
    "mdx23c",
    "scnet",
    "bandit_v2",
    "bandit",
    "vr",
)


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


@final
class LocalModelImportDialog(tk.Toplevel):
    """Modal dialog for importing a local user checkpoint + YAML config with strict safety checks."""

    def __init__(self, parent: tk.Toplevel, model_manager: ModelManager) -> None:
        super().__init__(parent)
        self.withdraw()
        t = get_translations()
        lt = t.local_import
        self.title(lt.title)
        self.model_manager: ModelManager = model_manager
        self.imported_model_id: str | None = None

        parent.update_idletasks()
        pw = max(500, parent.winfo_width())
        ph = max(360, parent.winfo_height())
        width, height = 560, 320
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

        ttk.Label(frame, text=lt.storage_policy).grid(row=4, column=0, sticky="w", pady=5)
        self.policy_var = tk.StringVar(value="copy")
        policy_frame = ttk.Frame(frame)
        policy_frame.grid(row=4, column=1, columnspan=2, sticky="w", padx=6, pady=5)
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
        note.grid(row=5, column=0, columnspan=3, sticky="w", pady=(8, 10))

        btns = ttk.Frame(frame)
        btns.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Button(btns, text=lt.btn_import, style="Action.TButton", command=self._on_import).pack(
            side="right", padx=(6, 0)
        )
        ttk.Button(btns, text=lt.btn_cancel, style="Action.TButton", command=self.destroy).pack(side="right")

        self.deiconify()

    def _browse_weights(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Select Model Weights",
            filetypes=[("Checkpoints", "*.safetensors *.ckpt *.pth *.pt *.th"), ("All Files", "*.*")],
        )
        if path:
            self.weights_var.set(path)
            if not self.name_var.get().strip():
                self.name_var.set(Path(path).stem)

    def _browse_config(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Select YAML Config",
            filetypes=[("YAML Config", "*.yaml *.yml *.json"), ("All Files", "*.*")],
        )
        if path:
            self.config_var.set(path)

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
class ModelSelectorDialog(tk.Toplevel):
    def __init__(
        self,
        parent: tk.Tk | tk.Toplevel,
        model_manager: ModelManager,
        current_model_id: str,
        *,
        cuda_available: bool = False,
        vram_gb: float = 0.0,
        on_models_changed: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.withdraw()
        t = get_translations()
        self.title(t.model_dialog.title)

        parent.update_idletasks()
        pw = max(780, parent.winfo_width())
        ph = max(560, parent.winfo_height())
        width = min(1120, max(860, int(pw * 0.92)))
        height = min(720, max(540, int(ph * 0.84)))
        x = max(0, parent.winfo_x() + (pw - width) // 2)
        y = max(0, parent.winfo_y() + (ph - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(min(740, width), min(460, height))

        self.transient(parent)
        _ = self.grab_set()

        apply_dark_titlebar(self)
        _ = self.configure(bg=COLOR_BG_DARK)

        self.model_manager: ModelManager = model_manager
        self.selected_model_id: str = current_model_id
        self._highlight_model_id: str | None = None
        self.active_model_removed: bool = False
        self._cuda_available: bool = cuda_available
        self._vram_gb: float = vram_gb
        self._on_models_changed: Callable[[], None] | None = on_models_changed

        self._download_thread: threading.Thread | None = None
        self._download_cancel_event: threading.Event | None = None
        self._downloading_model_id: str | None = None
        self._hub_events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._closing: bool = False
        self.protocol("WM_DELETE_WINDOW", self.destroy)

        lbl = ttk.Label(self, text=t.model_dialog.title, font=("-size", 12, "-weight", "bold"))
        lbl.pack(pady=(10, 6))

        # Search + Category + Installed Filter Bar + Cache Summary
        filter_frame = ttk.Frame(self)
        filter_frame.pack(fill="x", padx=10, pady=(0, 6))

        ttk.Label(filter_frame, text=t.model_dialog.search_label).pack(side="left", padx=(0, 6))
        self.search_var = tk.StringVar(value="")
        search_entry = ttk.Entry(filter_frame, textvariable=self.search_var, width=26)
        search_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        _ = self.search_var.trace_add("write", self._on_search_changed)

        ttk.Label(filter_frame, text=f"{t.model_dialog.col_category}:").pack(side="left", padx=(0, 6))
        self.category_var = tk.StringVar(value=t.model_dialog.category_all)
        self.cat_combo: ttk.Combobox = ttk.Combobox(
            filter_frame,
            textvariable=self.category_var,
            state="readonly",
            values=self._build_category_values(),
            width=18,
        )
        self.cat_combo.pack(side="left", padx=(0, 10))
        _ = self.cat_combo.bind("<<ComboboxSelected>>", lambda _: self._populate())

        self.only_installed_var = tk.BooleanVar(value=False)
        self.chk_only_installed = ttk.Checkbutton(
            filter_frame,
            text=t.model_dialog.only_installed,
            variable=self.only_installed_var,
            command=self._populate,
        )
        self.chk_only_installed.pack(side="left", padx=(0, 10))

        self.cache_lbl_var = tk.StringVar(value="")
        ttk.Label(filter_frame, textvariable=self.cache_lbl_var, foreground=COLOR_TEXT_MUTED).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(
            filter_frame,
            text=t.model_dialog.btn_open_cache,
            style="Compact.TButton",
            command=self._on_open_cache,
        ).pack(side="left")

        # Model Table
        tree_frame = ttk.Frame(self)
        tree_frame.pack(fill="both", expand=True, padx=10, pady=4)

        self.tree: ttk.Treeview = ttk.Treeview(
            tree_frame,
            columns=("Name", "Arch", "Category", "Stems", "Size", "Installed"),
            show="headings",
        )
        self.tree.heading("Name", text=t.model_dialog.col_name)
        self.tree.heading("Arch", text=t.model_dialog.col_arch)
        self.tree.heading("Category", text=t.model_dialog.col_category)
        self.tree.heading("Stems", text=t.model_dialog.col_stems)
        self.tree.heading("Size", text=t.model_dialog.col_size)
        self.tree.heading("Installed", text=t.model_dialog.col_installed)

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
        _ = self.tree.bind("<Double-1>", lambda _: self._on_select())
        _ = self.tree.bind("<<TreeviewSelect>>", lambda _: self._update_hub_panel())

        # Model Details & Storage / Compatibility Panel
        details_frame = ttk.LabelFrame(self, text=t.model_dialog.details_title, padding=8)
        details_frame.pack(fill="x", padx=10, pady=(4, 4))
        _ = details_frame.columnconfigure(0, weight=1)

        self.detail_title_var = tk.StringVar(value=t.model_dialog.details_none)
        ttk.Label(details_frame, textvariable=self.detail_title_var, font=("-size", 10, "-weight", "bold")).grid(
            row=0, column=0, sticky="w"
        )
        self.detail_device_var = tk.StringVar(value="")
        self.detail_device_lbl = ttk.Label(details_frame, textvariable=self.detail_device_var)
        self.detail_device_lbl.grid(row=0, column=1, sticky="e", padx=(10, 0))

        self.detail_stems_var = tk.StringVar(value="")
        ttk.Label(details_frame, textvariable=self.detail_stems_var, wraplength=580).grid(
            row=1, column=0, sticky="w", pady=(2, 0)
        )
        self.detail_presets_var = tk.StringVar(value="")
        ttk.Label(details_frame, textvariable=self.detail_presets_var, foreground=COLOR_TEXT_MUTED).grid(
            row=1, column=1, sticky="e", padx=(10, 0), pady=(2, 0)
        )

        self.detail_storage_var = tk.StringVar(value="")
        self.detail_storage_lbl = ttk.Label(details_frame, textvariable=self.detail_storage_var)
        self.detail_storage_lbl.grid(row=2, column=0, sticky="w", pady=(2, 0))
        self.detail_backend_var = tk.StringVar(value="")
        self.detail_backend_lbl = ttk.Label(details_frame, textvariable=self.detail_backend_var)
        self.detail_backend_lbl.grid(row=2, column=1, sticky="e", padx=(10, 0), pady=(2, 0))

        dl_row = ttk.Frame(details_frame)
        dl_row.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        _ = dl_row.columnconfigure(0, weight=1)
        self.download_pb = ttk.Progressbar(dl_row, mode="determinate", maximum=100, value=0)
        self.download_pb.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.download_status_var = tk.StringVar(value="")
        ttk.Label(dl_row, textvariable=self.download_status_var, width=42, anchor="e").grid(row=0, column=1, sticky="e")

        # Bottom Action Buttons
        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill="x", padx=10, pady=8)

        ttk.Button(
            btn_frame,
            text=t.model_dialog.btn_import_local,
            style="Compact.TButton",
            command=self._on_import_local,
        ).pack(side="left", padx=(0, 6))

        self.btn_remove: ttk.Button = ttk.Button(
            btn_frame,
            text=t.model_dialog.btn_remove_local,
            style="Compact.TButton",
            command=self._on_remove_local,
            state="disabled",
        )
        self.btn_remove.pack(side="left", padx=(0, 10))

        self.btn_download: ttk.Button = ttk.Button(
            btn_frame,
            text=t.model_dialog.btn_download,
            style="Compact.TButton",
            command=self._on_download,
            state="disabled",
        )
        self.btn_download.pack(side="left", padx=(0, 6))

        self.btn_cancel_download: ttk.Button = ttk.Button(
            btn_frame,
            text=t.model_dialog.btn_cancel_download,
            style="Compact.TButton",
            command=self._on_cancel_download,
            state="disabled",
        )
        self.btn_cancel_download.pack(side="left", padx=(0, 6))

        self.btn_delete_cache: ttk.Button = ttk.Button(
            btn_frame,
            text=t.model_dialog.btn_delete_cache,
            style="Compact.TButton",
            command=self._on_delete_cache,
            state="disabled",
        )
        self.btn_delete_cache.pack(side="left")

        ttk.Button(
            btn_frame,
            text=t.model_dialog.btn_select,
            command=self._on_select,
            style="Action.TButton",
        ).pack(side="right", padx=(5, 0))
        ttk.Button(
            btn_frame,
            text=t.model_dialog.btn_cancel,
            command=self.destroy,
            style="Action.TButton",
        ).pack(side="right")

        self._refresh_cache_summary()
        self._populate()
        _ = self.after(40, self._poll_hub_events)
        self.deiconify()

    def _poll_hub_events(self) -> None:
        if self._closing or not self.winfo_exists():
            return
        while True:
            try:
                kind, data = self._hub_events.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                model_name, pct, detail = data
                self._apply_download_progress(model_name, pct, detail)
            elif kind == "done":
                mid, model_name, cancelled, err_msg = data
                self._on_download_finished(mid, model_name, cancelled=cancelled, err_msg=err_msg)
        if not self._closing and self.winfo_exists():
            _ = self.after(40, self._poll_hub_events)

    def destroy(self) -> None:
        self._closing = True
        if self._download_cancel_event is not None:
            self._download_cancel_event.set()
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

    def _on_search_changed(self, *_args: object) -> None:
        self._populate()

    def _matches_filter(self, m: ModelMetadata, query: str, category: str) -> bool:
        if self.only_installed_var.get() and not m.installed:
            return False
        all_label = get_translations().model_dialog.category_all
        if category not in ("All", all_label) and m.category != category:
            return False
        if not query:
            return True
        hay = f"{m.name} {m.id} {m.architecture} {m.category} {' '.join(m.stems)}".lower()
        return query in hay

    def _populate(self) -> None:
        for existing in self.tree.get_children():
            self.tree.delete(existing)

        query = self.search_var.get().strip().lower()
        cat_filter = self.category_var.get()
        target_id = self._highlight_model_id or self.selected_model_id
        resolved_target = self.model_manager.resolve_model_id(target_id)

        all_models = self.model_manager.get_all_models()
        all_models.sort(key=lambda m: (not m.installed, m.source != "builtin", m.category, m.name.lower()))

        for m in all_models:
            if not self._matches_filter(m, query, cat_filter):
                continue
            installed_str = self._format_installed_label(m)
            stems_str = ", ".join(m.stems[:4]) + ("..." if len(m.stems) > 4 else "")
            iid = self.tree.insert(
                "",
                "end",
                iid=m.id,
                values=(m.name, m.architecture or "-", m.category, stems_str, _format_size(m.size_bytes), installed_str),
            )
            if m.id in (target_id, resolved_target):
                _ = self.tree.selection_set(iid)
                _ = self.tree.see(iid)
        self._update_hub_panel()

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

    def _update_hub_panel(self) -> None:
        t = get_translations()
        mt = t.model_dialog
        is_downloading = self._downloading_model_id is not None

        selected = self.tree.selection()
        info: ModelHubInfo | None = None
        if selected:
            info = self.model_manager.get_model_hub_info(
                selected[0],
                cuda_available=self._cuda_available,
                vram_gb=self._vram_gb,
            )

        if info is None:
            self.detail_title_var.set(mt.details_none)
            self.detail_device_var.set("")
            self.detail_stems_var.set("")
            self.detail_presets_var.set("")
            self.detail_storage_var.set("")
            self.detail_backend_var.set("")
            _ = self.btn_remove.config(state="disabled")
            _ = self.btn_download.config(state="disabled")
            _ = self.btn_cancel_download.config(state="normal" if is_downloading else "disabled")
            _ = self.btn_delete_cache.config(state="disabled")
            return

        spec = info.spec
        meta = info.metadata
        self.detail_title_var.set(f"{spec.name}  [{spec.architecture} / {spec.source.value}]")

        stems_parts = list(spec.stems)
        stems_parts.extend(f"{d.name} (derived)" for d in spec.derived_outputs)
        self.detail_stems_var.set(mt.detail_stems_fmt.format(stems=", ".join(stems_parts)))
        presets_str = ", ".join(p.label for p in spec.presets) if spec.presets else "-"
        self.detail_presets_var.set(mt.detail_presets_fmt.format(presets=presets_str))

        if info.backend_state == BackendState.AVAILABLE:
            self.detail_backend_var.set(mt.detail_backend_ok.format(backend=spec.backend_id))
            _ = self.detail_backend_lbl.config(foreground=COLOR_STATUS_SUCCESS)
        else:
            self.detail_backend_var.set(mt.detail_backend_missing.format(backend=spec.backend_id))
            _ = self.detail_backend_lbl.config(foreground=COLOR_STATUS_DANGER)

        if info.device_compatibility == DeviceCompatibility.COMPATIBLE:
            self.detail_device_var.set(mt.detail_device_cuda)
            _ = self.detail_device_lbl.config(foreground=COLOR_STATUS_SUCCESS)
        elif info.device_compatibility == DeviceCompatibility.CPU_ONLY:
            self.detail_device_var.set(mt.detail_device_cpu_only)
            _ = self.detail_device_lbl.config(foreground=COLOR_TEXT_MUTED)
        elif info.device_compatibility == DeviceCompatibility.INSUFFICIENT_VRAM_WARNING:
            self.detail_device_var.set(mt.detail_device_vram_warn.format(detail=info.device_detail or ""))
            _ = self.detail_device_lbl.config(foreground=COLOR_STATUS_WARNING)
        else:
            self.detail_device_var.set(mt.detail_device_incompat.format(detail=info.device_detail or ""))
            _ = self.detail_device_lbl.config(foreground=COLOR_STATUS_DANGER)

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

        is_local = meta.source == ModelSource.LOCAL.value
        _ = self.btn_remove.config(state="normal" if (is_local and not is_downloading) else "disabled")
        has_urls = any(bool(a.urls) for a in spec.artifacts if a.required)
        can_download = (
            not is_downloading
            and not is_local
            and has_urls
            and info.weights_state != WeightsState.PRESENT
        )
        can_delete_cache = not is_downloading and not is_local and info.managed_bytes > 0
        _ = self.btn_download.config(state="normal" if can_download else "disabled")
        _ = self.btn_cancel_download.config(state="normal" if is_downloading else "disabled")
        _ = self.btn_delete_cache.config(state="normal" if can_delete_cache else "disabled")

    def _on_open_cache(self) -> None:
        cache_dir = self.model_manager.get_managed_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            _ = os.startfile(cache_dir)  # type: ignore[attr-defined]

    def _on_download(self) -> None:
        if self._downloading_model_id is not None:
            return
        selected = self.tree.selection()
        if not selected:
            return
        mid = selected[0]
        meta = self.model_manager.get_model(mid)
        if meta is None or meta.source == ModelSource.LOCAL.value:
            return

        cancel_event = threading.Event()
        self._download_cancel_event = cancel_event
        self._downloading_model_id = mid
        _ = self.download_pb.configure(value=0)
        mt = get_translations().model_dialog
        self.download_status_var.set(mt.status_downloading_fmt.format(name=meta.name, detail="0%"))
        self._update_hub_panel()

        model_name = meta.name

        def _on_progress(_stage: str, pct: float, detail: str) -> None:
            if not self._closing:
                self._hub_events.put(("progress", (model_name, pct, detail)))

        def _worker() -> None:
            err_msg: str | None = None
            cancelled = False
            try:
                _ = self.model_manager.download_model(
                    mid,
                    progress_cb=_on_progress,
                    cancel_event=cancel_event,
                )
            except ArtifactError as exc:
                if exc.code == "DOWNLOAD_CANCELLED":
                    cancelled = True
                else:
                    err_msg = f"[{exc.code}] {exc.message}"
            except Exception as exc:
                err_msg = str(exc)

            if not self._closing:
                self._hub_events.put(("done", (mid, model_name, cancelled, err_msg)))

        self._download_thread = threading.Thread(target=_worker, daemon=True)
        self._download_thread.start()

    def _apply_download_progress(self, name: str, pct: float, detail: str) -> None:
        if self._closing or not self.winfo_exists():
            return
        mt = get_translations().model_dialog
        _ = self.download_pb.configure(value=max(0, min(100, int(pct * 100))))
        self.download_status_var.set(mt.status_downloading_fmt.format(name=name, detail=detail))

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
        self._downloading_model_id = None
        self._download_cancel_event = None
        self._download_thread = None

        if cancelled:
            _ = self.download_pb.configure(value=0)
            self.download_status_var.set(mt.status_download_cancelled)
        elif err_msg is not None:
            _ = self.download_pb.configure(value=0)
            self.download_status_var.set("")
            _ = messagebox.showerror(mt.download_err_title, err_msg, parent=self)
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
        if self._download_cancel_event is not None:
            self._download_cancel_event.set()

    def _on_delete_cache(self) -> None:
        selected = self.tree.selection()
        if not selected or self._downloading_model_id is not None:
            return
        mid = selected[0]
        info = self.model_manager.get_model_hub_info(mid)
        if info is None or info.managed_bytes <= 0 or info.spec.source == ModelSource.LOCAL:
            return
        mt = get_translations().model_dialog
        size_str = _format_size(info.managed_bytes)
        if not messagebox.askyesno(
            mt.confirm_delete_title,
            mt.confirm_delete_body.format(name=info.spec.name, size=size_str),
            parent=self,
        ):
            return
        try:
            freed = self.model_manager.delete_model_cache(mid)
        except Exception as exc:
            _ = messagebox.showerror(mt.delete_err_title, str(exc), parent=self)
            return

        _ = self.download_pb.configure(value=0)
        self.download_status_var.set(mt.status_deleted_fmt.format(name=info.spec.name, size=_format_size(freed)))
        if self.only_installed_var.get() and not info.metadata.installed:
            self._populate()
        else:
            self.refresh_statuses()
        if self._on_models_changed is not None:
            self._on_models_changed()

    def _on_import_local(self) -> None:
        t = get_translations()
        dlg = LocalModelImportDialog(self, self.model_manager)
        self.wait_window(dlg)
        if dlg.imported_model_id:
            # Highlight imported model without committing selected_model_id until user confirms Select
            self._highlight_model_id = dlg.imported_model_id
            cat_vals = self._build_category_values()
            self.cat_combo["values"] = cat_vals
            self.category_var.set(t.model_dialog.category_all)
            self.search_var.set("")
            self._populate()

    def _on_remove_local(self) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        mid = selected[0]
        meta = self.model_manager.get_model(mid)
        if meta is None or meta.source != "local":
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
            self._populate()

    def _on_select(self) -> None:
        selected = self.tree.selection()
        if selected:
            self.selected_model_id = selected[0]
            self.destroy()
