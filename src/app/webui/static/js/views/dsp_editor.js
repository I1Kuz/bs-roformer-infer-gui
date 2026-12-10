// Schema-driven DSP step editor (sliders / selects / toggles generated from lab_dsp_schema).

import { act } from "../actions.js";
import { closeModal, h, showModal, toggle } from "../dom.js";
import { store, t } from "../store.js";

export async function loadDspSchema(force = false) {
  const lang = store.state?.language || "en";
  if (!force && store.dspSchema && store.dspSchemaLang === lang) return store.dspSchema;
  const res = await act("lab_dsp_schema");
  if (res) {
    store.dspSchema = res;
    store.dspSchemaLang = lang;
  }
  return store.dspSchema;
}

export function opLabel(op) {
  return store.dspSchema?.operations?.[op]?.label || op;
}

function fmtNum(v, step) {
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  const dec = step && step < 1 ? Math.min(3, String(step).split(".")[1]?.length || 1) : 0;
  return n.toFixed(dec);
}

/** Short human summary of a step's params for the pipeline list. */
export function describeParams(op, params) {
  const sch = store.dspSchema?.operations?.[op];
  if (!sch) return Object.entries(params || {}).map(([k, v]) => `${k}=${v}`).join(", ");
  const parts = [];
  for (const p of sch.params) {
    if (!(p.key in (params || {}))) continue;
    const v = params[p.key];
    if (p.default === v && p.kind !== "path") continue;
    if (p.kind === "bool") { if (v) parts.push(p.label); continue; }
    if (p.kind === "path") { parts.push(String(v).split(/[\\/]/).pop()); continue; }
    if (p.kind === "enum") { parts.push(p.choice_labels?.[v] || v); continue; }
    if (p.kind === "str") continue;
    parts.push(`${p.label} ${fmtNum(v, p.step)}${p.unit ? ` ${p.unit}` : ""}`);
  }
  return parts.join(" · ") || t("web.dsp_defaults", "defaults");
}

function fieldFor(p, values, onChange) {
  const cur = p.key in values ? values[p.key] : p.default;
  const unit = p.unit ? h("small", { class: "dim" }, p.unit) : null;

  if (p.kind === "bool") {
    return h("div", { class: "row dsp-field" }, h("span", {}, p.label), toggle(Boolean(cur), (v) => onChange(p.key, v)));
  }
  if (p.kind === "enum" || (p.kind === "int" && p.choices?.length)) {
    const sel = h("select", { "aria-label": p.label },
      ...p.choices.map((c) => h("option", { value: String(c), selected: String(c) === String(cur) }, p.choice_labels?.[String(c)] || String(c))));
    sel.addEventListener("change", () => onChange(p.key, p.kind === "int" ? Number(sel.value) : sel.value));
    return h("div", { class: "row dsp-field" }, h("span", {}, p.label), sel);
  }
  if (p.kind === "path") {
    const input = h("input", { type: "text", value: cur || "", placeholder: "…", "aria-label": p.label });
    input.addEventListener("input", () => onChange(p.key, input.value));
    const browse = h("button", {
      type: "button",
      onclick: async () => {
        const res = await act(p.key === "plugin_path" ? "lab_pick_plugin" : "lab_pick_reference");
        if (res?.path) { input.value = res.path; onChange(p.key, res.path); }
      },
    }, t("web.btn_browse", "Browse"));
    return h("div", { class: "dsp-field dsp-path" }, h("span", {}, p.label), h("div", { class: "lab-file-row" }, input, browse));
  }
  if (p.kind === "str") {
    const ta = h("textarea", { rows: "3", "aria-label": p.label }, String(cur ?? ""));
    ta.addEventListener("input", () => onChange(p.key, ta.value));
    return h("div", { class: "dsp-field dsp-path" }, h("span", {}, p.label), ta);
  }

  // Numeric: slider + exact number box. zero_disables adds 0 ("off") below the range.
  const lo = p.zero_disables ? 0 : p.min;
  const enabled = !(p.optional && (cur === null || cur === undefined));
  const startVal = cur ?? p.min ?? 0;
  const num = h("input", { type: "number", step: String(p.step || 0.1), min: String(lo), max: String(p.max), value: fmtNum(startVal, p.step), "aria-label": p.label });
  const range = h("input", { type: "range", step: String(p.step || 0.1), min: String(lo), max: String(p.max), value: String(startVal), "aria-label": p.label });
  const offTag = h("small", { class: "dim dsp-off" }, p.zero_disables && Number(startVal) === 0 ? t("web.dsp_off", "off") : "");
  const commit = (raw) => {
    let v = Number(raw);
    if (!Number.isFinite(v)) return;
    if (p.zero_disables && v > 0 && v < p.min) v = p.min;
    onChange(p.key, p.kind === "int" ? Math.round(v) : v);
    offTag.textContent = p.zero_disables && v === 0 ? t("web.dsp_off", "off") : "";
  };
  range.addEventListener("input", () => { num.value = fmtNum(range.value, p.step); commit(range.value); });
  num.addEventListener("change", () => { range.value = num.value; commit(num.value); });
  const setDisabled = (dis) => { num.disabled = dis; range.disabled = dis; };
  setDisabled(!enabled);
  const label = h("span", {}, p.label);
  const optToggle = p.optional
    ? toggle(enabled, (v) => { setDisabled(!v); onChange(p.key, v ? Number(num.value) : null); })
    : null;
  return h("div", { class: "dsp-field dsp-num" },
    h("div", { class: "dsp-num-head" }, optToggle, label, offTag, h("span", { class: "dsp-num-val" }, num, unit)),
    range,
  );
}

/**
 * Opens the editor. ``initial`` = { operation, params } or null for a new step.
 * ``onSave`` receives { operation, params } and returns true when accepted (modal then closes).
 */
export async function openDspStepEditor(initial, onSave, { title } = {}) {
  const schema = await loadDspSchema();
  if (!schema) return;
  const ops = Object.keys(schema.operations);
  let op = initial?.operation || "true_peak_limiter";
  let values = { ...(initial?.params || {}) };
  const fieldsBox = h("div", { class: "dsp-fields" });
  const addonNote = h("div", { class: "dim dsp-addon-note" });

  const paint = () => {
    const sch = schema.operations[op];
    fieldsBox.replaceChildren(...sch.params.map((p) => fieldFor(p, values, (k, v) => {
      if (v === null) delete values[k];
      else values[k] = v;
    })));
    addonNote.textContent = sch.addon
      ? t("web.dsp_addon_needed", "Needs the “{addon}” add-on (Models › Add-ons).", { addon: sch.addon })
      : "";
  };

  const groups = [
    [t("web.dsp_group_cleanup", "Clean-up"), ["trim_silence", "highpass", "noise_gate", "loudness_normalize", "fade"]],
    [t("web.dsp_group_master", "Mastering"), ["master_eq", "compressor", "multiband_compressor", "deesser", "saturator", "stereo_imager", "true_peak_limiter", "reference_master", "dither"]],
    [t("web.dsp_group_addons", "Add-ons"), ["matchering_master", "vst3_fx", "audiosr_upscale"]],
  ];
  const opSel = h("select", { "aria-label": t("web.dsp_operation", "Operation") },
    ...groups.map(([label, list]) => h("optgroup", { label },
      ...list.filter((o) => ops.includes(o)).map((o) => h("option", { value: o, selected: o === op }, schema.operations[o].label)))));
  opSel.addEventListener("change", () => { op = opSel.value; values = {}; paint(); });
  if (initial) opSel.disabled = true;
  paint();

  showModal({
    title: title || (initial ? t("web.dsp_edit_title", "Edit DSP Step") : t("lab.btn_add_dsp", "+ DSP Step")),
    sub: "cpu dsp",
    body: [
      h("div", { class: "row" }, h("span", {}, t("web.dsp_operation", "Operation")), opSel),
      addonNote,
      fieldsBox,
    ],
    actions: [
      h("button", { type: "button", class: "ghost", onclick: closeModal }, t("web.modal_cancel", "Cancel")),
      h("button", {
        type: "button", class: "ghost",
        onclick: () => { values = {}; paint(); },
      }, t("web.dsp_reset", "Reset")),
      h("button", {
        type: "button", class: "primary",
        onclick: async () => {
          const ok = await onSave({ operation: op, params: { ...values } });
          if (ok) closeModal();
        },
      }, initial ? t("web.btn_apply", "Apply") : t("web.modal_confirm", "Add step")),
    ],
  });
}
