"""Per-architecture parameter block, preset selector and export-stem selection for the main window.

The shared controls (chunk preset / overlap slider / batch / TTA) stay in the main settings frame; this panel
owns the remaining schema fields of the selected model (Demucs segment/shifts/seed, VR window/aggression,
MDX23C/SCNet/Bandit/Apollo chunk_samples/overlap steps) plus which stems and derived outputs are exported.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Mapping, Sequence
from tkinter import ttk
from typing import final

from app.core.i18n import get_translations
from app.core.validation import ContractValidationError
from app.gui.styles import COLOR_STATUS_WARNING, COLOR_TEXT_MUTED
from app.inference.job_builder import COMMON_CONTROL_KEYS, parse_option_text
from app.models.contracts import ModelPresetSpec, ModelSpec, ParameterFieldSpec

OptionValue = int | float | bool | str | None

_PARAMS_PER_ROW = 3


def extra_param_keys(spec: ModelSpec | None) -> list[str]:
    """Schema keys edited by this panel (everything the shared main-window controls do not cover)."""
    if spec is None:
        return []
    return [k for k in spec.parameter_schema if k not in COMMON_CONTROL_KEYS]


def compact_overrides(spec: ModelSpec, values: Mapping[str, OptionValue]) -> dict[str, OptionValue]:
    """Keeps only schema-known values that differ from the schema default (what is worth persisting)."""
    out: dict[str, OptionValue] = {}
    for key, val in values.items():
        field_spec = spec.parameter_schema.get(key)
        if field_spec is None or val == field_spec.default:
            continue
        out[key] = val
    return out


def resolve_export_selection(
    spec: ModelSpec,
    saved_export: Sequence[str] | None,
    saved_derived: Sequence[str] | None,
) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None]:
    """Maps saved per-model choices to snapshot arguments; unknown names are dropped (spec may have changed).

    Returns (export_stems, derived_outputs_enabled): None means "model default" for both.
    """
    derived: tuple[str, ...] | None = None
    if saved_derived is not None:
        allowed = {d.name for d in spec.derived_outputs}
        derived = tuple(dict.fromkeys(n for n in saved_derived if n in allowed))

    export: tuple[str, ...] | None = None
    if saved_export is not None:
        chosen = set(saved_export)
        ordered = tuple(s for s in spec.stems if s in chosen)
        export = None if ordered == spec.stems else ordered
        effective_derived = derived if derived is not None else tuple(
            d.name for d in spec.derived_outputs if d.default_enabled
        )
        if not ordered and not effective_derived:
            export = None  # nothing would be written: fall back to exporting every stem
    return export, derived


def format_value(field_spec: ParameterFieldSpec, value: OptionValue) -> str:
    if value is None:
        return get_translations().settings.auto_value
    if field_spec.type == "float" and isinstance(value, float):
        return f"{value:g}"
    return str(value)


@final
class ModelParamsPanel(ttk.LabelFrame):
    """Dynamic parameter editor bound to one ModelSpec at a time."""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        on_values_changed: Callable[[], None],
        on_preset_selected: Callable[[ModelPresetSpec], None],
        on_reset: Callable[[], None],
        on_export_changed: Callable[[], None],
    ) -> None:
        t = get_translations().settings
        super().__init__(parent, text=t.model_params, padding=(10, 6))
        self._on_values_changed = on_values_changed
        self._on_preset_selected = on_preset_selected
        self._on_reset = on_reset
        self._on_export_changed = on_export_changed
        self.spec: ModelSpec | None = None
        self._values: dict[str, OptionValue] = {}
        self._vars: dict[str, tk.StringVar | tk.BooleanVar] = {}
        self._labels: dict[str, ttk.Label] = {}
        self._stem_vars: dict[str, tk.BooleanVar] = {}
        self._derived_vars: dict[str, tk.BooleanVar] = {}
        self._suspend = False

        top = ttk.Frame(self)
        top.pack(fill="x")
        self.lbl_preset = ttk.Label(top, text=t.preset)
        self.lbl_preset.pack(side="left", padx=(0, 4))
        self.preset_var = tk.StringVar(value=t.preset_custom)
        self.preset_combo = ttk.Combobox(top, textvariable=self.preset_var, state="readonly", width=16)
        self.preset_combo.pack(side="left", padx=(0, 10))
        _ = self.preset_combo.bind("<<ComboboxSelected>>", lambda _e: self._preset_chosen())
        self.btn_reset = ttk.Button(top, text=t.reset_params, command=self._reset_clicked)
        self.btn_reset.pack(side="left")
        self.status_var = tk.StringVar(value="")
        self.status_lbl = ttk.Label(top, textvariable=self.status_var, foreground=COLOR_STATUS_WARNING)
        self.status_lbl.pack(side="left", padx=(12, 0))

        self.params_frame = ttk.Frame(self)
        self.params_frame.pack(fill="x", pady=(6, 0))
        self.export_frame = ttk.Frame(self)
        self.export_frame.pack(fill="x", pady=(6, 0))

    # ------------------------------------------------------------------
    # Model binding
    # ------------------------------------------------------------------

    def set_model(
        self,
        spec: ModelSpec | None,
        values: Mapping[str, OptionValue],
        *,
        export_stems: tuple[str, ...] | None,
        derived_outputs: tuple[str, ...] | None,
    ) -> None:
        """Rebuilds the editor for spec; values holds effective options (defaults + saved overrides)."""
        self.spec = spec
        self.status_var.set("")
        self._build_params(values)
        self._build_export(export_stems, derived_outputs)
        presets = list(spec.presets) if spec is not None else []
        t = get_translations().settings
        self.preset_combo["values"] = [p.label for p in presets] + [t.preset_custom]
        _ = self.preset_combo.config(state="readonly" if presets else "disabled")
        _ = self.btn_reset.config(state="normal" if extra_param_keys(spec) else "disabled")

    def _build_params(self, values: Mapping[str, OptionValue]) -> None:
        for child in self.params_frame.winfo_children():
            child.destroy()
        self._vars.clear()
        self._labels.clear()
        self._values = {}
        spec = self.spec
        keys = extra_param_keys(spec)
        t = get_translations().settings
        if spec is None or not keys:
            ttk.Label(self.params_frame, text=t.no_extra_params, foreground=COLOR_TEXT_MUTED).grid(
                row=0, column=0, sticky="w"
            )
            return
        for idx, key in enumerate(keys):
            field_spec = spec.parameter_schema[key]
            value = values.get(key, field_spec.default)
            self._values[key] = value
            row, col = divmod(idx, _PARAMS_PER_ROW)
            label = ttk.Label(self.params_frame, text=self._param_label(key))
            label.grid(row=row, column=col * 2, sticky="w", padx=(0 if col == 0 else 14, 4), pady=2)
            self._labels[key] = label
            self._make_editor(key, field_spec, value).grid(row=row, column=col * 2 + 1, sticky="w", pady=2)

    def _make_editor(self, key: str, field_spec: ParameterFieldSpec, value: OptionValue) -> ttk.Widget:
        if field_spec.type == "bool":
            bvar = tk.BooleanVar(value=bool(value))
            self._vars[key] = bvar
            return ttk.Checkbutton(self.params_frame, variable=bvar, command=lambda k=key: self._commit(k))
        if field_spec.type == "enum" and field_spec.enum is not None:
            evar = tk.StringVar(value=str(value))
            self._vars[key] = evar
            combo = ttk.Combobox(
                self.params_frame, textvariable=evar, state="readonly", values=list(field_spec.enum), width=10
            )
            _ = combo.bind("<<ComboboxSelected>>", lambda _e, k=key: self._commit(k))
            return combo
        svar = tk.StringVar(value=format_value(field_spec, value))
        self._vars[key] = svar
        entry = ttk.Entry(self.params_frame, textvariable=svar, width=10)
        _ = entry.bind("<FocusOut>", lambda _e, k=key: self._commit(k))
        _ = entry.bind("<Return>", lambda _e, k=key: self._commit(k))
        return entry

    @staticmethod
    def _display(field_spec: ParameterFieldSpec, value: OptionValue) -> str:
        return str(value) if field_spec.type == "enum" else format_value(field_spec, value)

    def _param_label(self, key: str) -> str:
        t = get_translations().settings
        text = getattr(t, f"param_{key}", None)
        return text if isinstance(text, str) else key.replace("_", " ").capitalize()

    def _build_export(self, export_stems: tuple[str, ...] | None, derived: tuple[str, ...] | None) -> None:
        for child in self.export_frame.winfo_children():
            child.destroy()
        self._stem_vars.clear()
        self._derived_vars.clear()
        spec = self.spec
        if spec is None:
            return
        t = get_translations().settings
        # A single-stem model without derived outputs has nothing to choose.
        if len(spec.stems) <= 1 and not spec.derived_outputs:
            return
        ttk.Label(self.export_frame, text=t.export_label).pack(side="left", padx=(0, 6))
        selected = set(spec.stems if export_stems is None else export_stems)
        for stem in spec.stems:
            var = tk.BooleanVar(value=stem in selected)
            self._stem_vars[stem] = var
            ttk.Checkbutton(self.export_frame, text=stem, variable=var, command=self._export_toggled).pack(
                side="left", padx=(0, 8)
            )
        enabled = (
            {d.name for d in spec.derived_outputs if d.default_enabled} if derived is None else set(derived)
        )
        for d_spec in spec.derived_outputs:
            dvar = tk.BooleanVar(value=d_spec.name in enabled)
            self._derived_vars[d_spec.name] = dvar
            ttk.Checkbutton(
                self.export_frame,
                text=f"{d_spec.name} {t.derived_suffix}",
                variable=dvar,
                command=self._export_toggled,
            ).pack(side="left", padx=(0, 8))

    # ------------------------------------------------------------------
    # Value access
    # ------------------------------------------------------------------

    def values(self) -> dict[str, OptionValue]:
        """Current validated values of the panel's fields."""
        return dict(self._values)

    def set_values(self, values: Mapping[str, OptionValue]) -> None:
        """Programmatic update (preset/reset) without firing on_values_changed."""
        spec = self.spec
        if spec is None:
            return
        self._suspend = True
        try:
            for key, val in values.items():
                field_spec = spec.parameter_schema.get(key)
                var = self._vars.get(key)
                if field_spec is None or var is None:
                    continue
                self._values[key] = val
                if isinstance(var, tk.BooleanVar):
                    var.set(bool(val))
                else:
                    var.set(self._display(field_spec, val))
        finally:
            self._suspend = False
        self.status_var.set("")

    def set_preset_indicator(self, preset_id: str | None) -> None:
        t = get_translations().settings
        spec = self.spec
        label = t.preset_custom
        if spec is not None and preset_id is not None:
            label = next((p.label for p in spec.presets if p.id == preset_id), t.preset_custom)
        self.preset_var.set(label)

    def export_selection(self) -> tuple[list[str], list[str]]:
        """(selected stems, enabled derived outputs) as shown in the checkboxes."""
        stems = [s for s, v in self._stem_vars.items() if v.get()]
        derived = [d for d, v in self._derived_vars.items() if v.get()]
        return stems, derived

    def has_export_choices(self) -> bool:
        return bool(self._stem_vars or self._derived_vars)

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _commit(self, key: str) -> None:
        if self._suspend or self.spec is None:
            return
        field_spec = self.spec.parameter_schema[key]
        var = self._vars[key]
        t = get_translations().settings
        if isinstance(var, tk.BooleanVar):
            value: OptionValue = field_spec.validate_value(bool(var.get()), key)
        else:
            try:
                value = parse_option_text(field_spec, var.get())
            except ContractValidationError as exc:
                self.status_var.set(t.invalid_param_fmt.format(name=self._param_label(key), error=exc.message))
                var.set(self._display(field_spec, self._values.get(key)))
                return
            # Normalize the text shown (e.g. "auto" -> "Auto", "3" -> "3.0" style for floats).
            var.set(self._display(field_spec, value))
        self.status_var.set("")
        if value == self._values.get(key):
            return
        self._values[key] = value
        self._on_values_changed()

    def _preset_chosen(self) -> None:
        spec = self.spec
        if spec is None:
            return
        label = self.preset_var.get()
        preset = next((p for p in spec.presets if p.label == label), None)
        if preset is not None:
            self._on_preset_selected(preset)

    def _reset_clicked(self) -> None:
        self._on_reset()

    def _export_toggled(self) -> None:
        stems, derived = self.export_selection()
        if not stems and not derived:
            # Revert: at least one output must be written.
            t = get_translations().settings
            self.status_var.set(t.export_nothing_selected)
            first = next(iter(self._stem_vars.values()), None)
            if first is not None:
                first.set(True)
        else:
            self.status_var.set("")
        self._on_export_changed()

    def refresh_translations(self) -> None:
        t = get_translations().settings
        _ = self.config(text=t.model_params)
        _ = self.lbl_preset.config(text=t.preset)
        _ = self.btn_reset.config(text=t.reset_params)
        for key, label in self._labels.items():
            _ = label.config(text=self._param_label(key))
