// SEPARATE page: SOURCE -> ENGINE -> OUTPUT, plus the ENGAGE bar.

import { act } from "../actions.js";
import { h, mount, panel, row, select, toast, toggle } from "../dom.js";
import { store, t } from "../store.js";

const OVERLAP_MIN = 1;
const OVERLAP_MAX = 16;

function sourcePanel(s) {
  const q = s.queue;
  const total = q.jobs.length;
  return panel(
    { title: t("web.panel_source", "Source"), sub: t("web.panel_source_sub", "input matrix") },
    h("div", { class: "drop", role: "button", tabIndex: 0, onclick: () => act("pick_files"), onkeydown: (e) => e.key === "Enter" && act("pick_files") },
      h("b", {}, t("web.drop_title", "Drop audio here")),
      t("web.drop_hint", "or choose files / a folder"),
    ),
    h("div", { class: "btnrow" },
      h("button", { type: "button", onclick: () => act("pick_files") }, `+ ${t("web.btn_add_files", "Add files")}`),
      h("button", { type: "button", onclick: () => act("pick_input_folder") }, `+ ${t("web.btn_add_folder", "Add folder")}`),
    ),
    h("div", { class: "mini" }, t("web.input_label", "Input folder")),
    row(t("web.input_label", "Folder"), s.settings.input_folder || "—", "path"),
    row(t("web.tracks_fmt", "{count} tracks queued", { count: "" }).replace(/\s+$/, "") || "Tracks", String(total)),
    row(t("status.pending", "Pending"), String(q.counts.pending)),
  );
}

function presetBar(m) {
  if (!m.presets.length) return null;
  const custom = !m.active_preset;
  return h("div", { class: "seg", role: "group", "aria-label": t("settings.preset", "Preset") },
    m.presets.map((p) => h("button", { type: "button", class: p.id === m.active_preset ? "on" : "", onclick: () => act("apply_preset", p.id) }, p.label)),
    h("button", { type: "button", class: custom ? "on" : "ghosted", tabIndex: -1 }, t("settings.preset_custom", "Custom")),
  );
}

function paramEditor(p) {
  if (p.type === "bool") return toggle(Boolean(p.value), (v) => act("set_param", p.key, v));
  if (p.type === "enum" && p.enum) return select(String(p.value), p.enum, (v) => act("set_param", p.key, v));
  const input = h("input", {
    type: "text",
    value: p.text,
    "aria-label": p.label,
    title: [p.min != null ? `min ${p.min}` : "", p.max != null ? `max ${p.max}` : "", p.nullable ? "Auto allowed" : ""].filter(Boolean).join(" · "),
  });
  const commit = () => {
    if (input.value.trim() !== p.text) act("set_param", p.key, input.value);
  };
  input.addEventListener("change", commit);
  input.addEventListener("keydown", (e) => e.key === "Enter" && input.blur());
  return input;
}

function enginePanel(s) {
  const m = s.model;
  if (!m) {
    return panel({ title: t("web.panel_engine", "Engine"), sub: t("web.panel_engine_sub", "neural core") },
      h("div", { class: "empty" }, t("model.no_model", "No model selected")),
      h("button", { class: "primary", type: "button", onclick: () => window.__bsrNav("models") }, t("web.btn_change_model", "Change model")),
    );
  }
  const st = s.settings;
  const chunkOpts = s.choices.chunk_size_preset.map((c) => ({ value: c.key, label: c.label }));
  const overlap = h("input", { type: "range", min: OVERLAP_MIN, max: OVERLAP_MAX, step: 1, value: st.overlap, "aria-label": t("settings.overlap", "Overlap") });
  const overlapVal = h("b", {}, String(st.overlap));
  const syncFill = () => overlap.style.setProperty("--fill", `${((overlap.value - OVERLAP_MIN) / (OVERLAP_MAX - OVERLAP_MIN)) * 100}%`);
  syncFill();
  overlap.addEventListener("input", () => { overlapVal.textContent = overlap.value; syncFill(); });
  overlap.addEventListener("change", () => act("update_settings", { overlap: Number(overlap.value) }));

  const precisionOpts = s.choices.precision.map((p) => ({ value: p, label: p === "auto" ? t("settings.precision_auto", "Auto") : p.toUpperCase() }));
  const precisionValue = s.choices.precision.includes(st.precision) ? st.precision : "auto";

  return panel(
    { title: t("web.panel_engine", "Engine"), sub: t("web.panel_engine_sub", "neural core"), live: s.queue.running },
    h("div", { class: "model" },
      h("div", { class: "ico", "aria-hidden": "true" }, (m.architecture || "?").replace(/_/g, " ").slice(0, 6)),
      h("div", { class: "info" },
        h("b", {}, m.name),
        h("small", {}, `${m.architecture} · ${m.stems.length} stems · `,
          h("span", { class: m.installed ? "st-ok" : "st-warn" }, m.installed ? t("web.status_installed", "Installed") : t("web.status_online", "Online"))),
        h("div", {},
          m.tags.map((x) => h("span", { class: "tag" }, x.replace(/_/g, " "))),
          m.vram_estimate_gb ? h("span", { class: `tag ${s.hardware.vram_gb && m.vram_estimate_gb > s.hardware.vram_gb ? "warn" : ""}` }, `~${m.vram_estimate_gb} GB VRAM`) : null),
      ),
      h("button", { class: "icon", type: "button", title: t("web.btn_change_model", "Change model"), "aria-label": t("web.btn_change_model", "Change model"), onclick: () => window.__bsrNav("models") }, "⇄"),
    ),
    h("div", { class: "mini" }, t("settings.preset", "Preset").replace(/:$/, "")),
    presetBar(m),
    m.common.chunk ? h("div", { class: "row" }, h("span", {}, t("settings.chunk_size", "Chunk").replace(/:$/, "")), select(st.chunk_size_preset, chunkOpts, (v) => act("update_settings", { chunk_size_preset: v }))) : null,
    m.common.overlap ? h("div", { class: "slider-row" }, h("label", {}, h("span", {}, t("settings.overlap", "Overlap").replace(/:$/, "")), overlapVal), overlap) : null,
    m.common.batch ? h("div", { class: "row" }, h("span", {}, t("settings.batch_size", "Batch").replace(/:$/, "")), select(String(st.batch_size), ["1", "2", "4", "8"], (v) => act("update_settings", { batch_size: Number(v) }))) : null,
    m.common.tta ? h("div", { class: "row" }, h("span", {}, "TTA"), toggle(st.tta, (v) => act("update_settings", { tta: v }))) : null,
    h("div", { class: "row" }, h("span", {}, t("settings.precision", "Precision").replace(/:$/, "")), select(precisionValue, precisionOpts, (v) => act("update_settings", { precision: v }))),
    m.params.length
      ? h("details", { class: "adv", open: store.advOpen || false, ontoggle: (e) => { store.advOpen = e.target.open; } },
          h("summary", {}, t("web.advanced_params", "Advanced parameters")),
          h("div", { class: "inner params-grid" },
            m.params.map((p) => h("div", { class: "row" }, h("span", {}, p.label), paramEditor(p))),
            h("div", { class: "btnrow" }, h("button", { class: "ghost", type: "button", onclick: () => act("reset_params") }, t("settings.reset_params", "Reset"))),
          ))
      : null,
  );
}

function outputPanel(s) {
  const m = s.model;
  const st = s.settings;
  const exportSet = new Set(m ? m.export_stems : []);
  const derived = m ? m.derived : [];
  const sendExport = (stems, der) => act("set_export", stems, der);
  const chips = m
    ? h("div", { class: "chips" },
        m.stems.map((name) => h("button", {
          type: "button", class: `chip ${exportSet.has(name) ? "on" : ""}`, "aria-pressed": exportSet.has(name),
          onclick: () => {
            const next = exportSet.has(name) ? m.export_stems.filter((x) => x !== name) : [...m.export_stems, name];
            sendExport(next, derived.filter((d) => d.enabled).map((d) => d.name));
          },
        }, name)),
        derived.map((d) => h("button", {
          type: "button", class: `chip derived ${d.enabled ? "on" : ""}`, "aria-pressed": d.enabled, title: t("settings.derived_suffix", "(derived)"),
          onclick: () => {
            const next = derived.filter((x) => (x.name === d.name ? !x.enabled : x.enabled)).map((x) => x.name);
            sendExport(m.export_stems, next);
          },
        }, `${d.name} ∑`)),
      )
    : h("div", { class: "dim" }, "—");

  return panel(
    { title: t("web.panel_output", "Output"), sub: t("web.panel_output_sub", "export grid") },
    h("div", { class: "mini" }, t("web.stems_label", "Stems")),
    chips,
    h("div", { class: "mini" }, t("web.format_label", "Format")),
    h("div", { class: "row" }, h("span", {}, t("settings.export_format", "Codec").replace(/:$/, "")), select(st.export_format, s.choices.export_format, (v) => act("update_settings", { export_format: v }))),
    h("div", { class: "row" }, h("span", {}, t("settings.sample_rate_mode", "Sample rate").replace(/:$/, "")), select(st.sample_rate_mode, s.choices.sample_rate_mode, (v) => act("update_settings", { sample_rate_mode: v }))),
    h("div", { class: "mini" }, t("web.target_label", "Target")),
    row(t("folders.output_folder", "Folder").replace(/:$/, ""), st.effective_output || "—", "path"),
    h("div", { class: "btnrow" },
      h("button", { type: "button", onclick: () => act("pick_output_folder") }, t("web.btn_browse", "Browse")),
      h("button", { type: "button", onclick: () => act("open_path", st.effective_output) }, t("web.btn_open", "Open")),
    ),
  );
}

function engageBar(s) {
  const q = s.queue;
  const running = q.running;
  const summary = t("web.queue_summary_fmt", "{pending} pending · {done} done · {failed} failed", q.counts);
  return h("div", { class: "engage" },
    h("div", { class: "hint" }, `» ${summary}${s.model ? ` · ${s.model.name}` : ""}`),
    h("button", {
      type: "button",
      class: `go ${running ? "stop" : "primary"}`,
      disabled: s.worker !== "online",
      onclick: async () => {
        if (running) await act("stop");
        else await act("start");
      },
    }, running ? `■ ${t("web.btn_stop", "Stop")}` : `${t("web.btn_engage", "Engage")} ▶`),
  );
}

export function renderSeparate(root, s, { boot = false } = {}) {
  if (!s) return;
  const panels = [sourcePanel(s), enginePanel(s), outputPanel(s)];
  if (boot) panels.forEach((p, i) => { p.classList.add("boot"); p.style.animationDelay = `${i * 70}ms`; });
  mount(root, ...panels, engageBar(s));
}

export function onDropped(result) {
  if (!result) return;
  toast(`+${result.added} / ${result.found}`);
}
