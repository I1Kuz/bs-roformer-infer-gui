"""UI-toolkit independent helpers for model parameters, presets and export selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from app.core.i18n import get_translations
from app.inference.job_builder import COMMON_CONTROL_KEYS
from app.models.contracts import ModelSpec, ParameterFieldSpec

OptionValue = int | float | bool | str | None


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
        effective_derived = (
            derived if derived is not None else tuple(d.name for d in spec.derived_outputs if d.default_enabled)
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
