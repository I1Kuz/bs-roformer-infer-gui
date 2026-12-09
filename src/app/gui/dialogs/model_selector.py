import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import final

from app.core.i18n import get_translations
from app.gui.styles import COLOR_BG_DARK
from app.gui.utils import apply_dark_titlebar
from app.models.local_store import LocalImportError, LocalStoragePolicy
from app.models.manager import ModelManager, ModelMetadata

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
    mb = size_bytes / (1024 * 1024)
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
    def __init__(self, parent: tk.Tk | tk.Toplevel, model_manager: ModelManager, current_model_id: str) -> None:
        super().__init__(parent)
        self.withdraw()
        t = get_translations()
        self.title(t.model_dialog.title)

        parent.update_idletasks()
        pw = max(720, parent.winfo_width())
        ph = max(500, parent.winfo_height())
        width = min(1040, max(780, int(pw * 0.9)))
        height = min(640, max(440, int(ph * 0.78)))
        x = max(0, parent.winfo_x() + (pw - width) // 2)
        y = max(0, parent.winfo_y() + (ph - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(min(680, width), min(380, height))

        self.transient(parent)
        _ = self.grab_set()

        apply_dark_titlebar(self)
        _ = self.configure(bg=COLOR_BG_DARK)

        self.model_manager: ModelManager = model_manager
        self.selected_model_id: str = current_model_id
        self._highlight_model_id: str | None = None
        self.active_model_removed: bool = False

        lbl = ttk.Label(self, text=t.model_dialog.title, font=("-size", 12, "-weight", "bold"))
        lbl.pack(pady=(10, 6))

        # Search + Category Filter Bar
        filter_frame = ttk.Frame(self)
        filter_frame.pack(fill="x", padx=10, pady=(0, 6))

        ttk.Label(filter_frame, text=t.model_dialog.search_label).pack(side="left", padx=(0, 6))
        self.search_var = tk.StringVar(value="")
        search_entry = ttk.Entry(filter_frame, textvariable=self.search_var, width=28)
        search_entry.pack(side="left", fill="x", expand=True, padx=(0, 12))
        _ = self.search_var.trace_add("write", self._on_search_changed)

        ttk.Label(filter_frame, text=f"{t.model_dialog.col_category}:").pack(side="left", padx=(0, 6))
        self.category_var = tk.StringVar(value=t.model_dialog.category_all)
        self.cat_combo: ttk.Combobox = ttk.Combobox(
            filter_frame,
            textvariable=self.category_var,
            state="readonly",
            values=self._build_category_values(),
            width=20,
        )
        self.cat_combo.pack(side="left")
        _ = self.cat_combo.bind("<<ComboboxSelected>>", lambda _: self._populate())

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
        _ = self.tree.column("Installed", stretch=False, width=130, minwidth=110)

        def _scroll_tree(*args: str) -> None:
            _ = self.tree.tk.call(str(self.tree), "yview", *args)

        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=_scroll_tree)
        _ = self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        _ = self.tree.bind("<Double-1>", lambda _: self._on_select())
        _ = self.tree.bind("<<TreeviewSelect>>", lambda _: self._update_remove_button())

        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill="x", padx=10, pady=10)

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
        self.btn_remove.pack(side="left")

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

        self._populate()
        self.deiconify()

    def _build_category_values(self) -> list[str]:
        all_label = get_translations().model_dialog.category_all
        all_models = self.model_manager.get_all_models()
        return [all_label, *sorted({m.category for m in all_models if m.category})]

    def _on_search_changed(self, *_args: object) -> None:
        self._populate()

    def _matches_filter(self, m: ModelMetadata, query: str, category: str) -> bool:
        all_label = get_translations().model_dialog.category_all
        if category not in ("All", all_label) and m.category != category:
            return False
        if not query:
            return True
        hay = f"{m.name} {m.id} {m.architecture} {m.category} {' '.join(m.stems)}".lower()
        return query in hay

    def _populate(self) -> None:
        t = get_translations()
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
            installed_str = t.model_dialog.installed_yes if m.installed else t.model_dialog.installed_no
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
        self._update_remove_button()

    def refresh_statuses(self) -> None:
        """Updates the Installed column of visible rows after background SHA-256 verification."""
        if not self.winfo_exists():
            return
        t = get_translations()
        for iid in self.tree.get_children():
            m = self.model_manager.get_model(iid)
            if m is None:
                continue
            installed_str = t.model_dialog.installed_yes if m.installed else t.model_dialog.installed_no
            _ = self.tree.set(iid, "Installed", installed_str)

    def _update_remove_button(self) -> None:
        selected = self.tree.selection()
        if selected:
            m = self.model_manager.get_model(selected[0])
            if m is not None and m.source == "local":
                _ = self.btn_remove.config(state="normal")
                return
        _ = self.btn_remove.config(state="disabled")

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
