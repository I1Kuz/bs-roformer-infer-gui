// BENCH page: SETUP | LIVE RESULTS | HISTORY.

import { act } from "../actions.js";
import { h, meter, mount, panel, toast, toggle } from "../dom.js";
import { store, t } from "../store.js";

const ui = {
  selectedIds: new Set(),
  initialized: false,
  warmup: true,
  keepOutputs: false,
  progressHigh: 0,
};

function benchState(s) {
  return (
    s?.bench || {
      running: false,
      input_file: "",
      warmup: true,
      keep_outputs: false,
      progress: null,
      error: "",
      available_models: [],
      outcomes: [],
      history: [],
    }
  );
}

function rerender() {
  if (store.page === "bench") renderBench(document.getElementById("page-bench"), store.state);
}

function fmtSec(val, digits = 2) {
  return val == null || !Number.isFinite(Number(val)) ? "—" : `${Number(val).toFixed(digits)}s`;
}

function fmtNum(val, suffix = "", digits = 2) {
  return val == null || !Number.isFinite(Number(val)) ? "—" : `${Number(val).toFixed(digits)}${suffix}`;
}

function fmtDevPrec(row) {
  if (!row.device) return "—";
  return row.precision ? `${row.device} / ${row.precision}` : row.device;
}

function syncSelection(models) {
  const validIds = new Set(models.map((m) => m.id));
  for (const id of [...ui.selectedIds]) {
    if (!validIds.has(id)) ui.selectedIds.delete(id);
  }
  if (!ui.initialized && models.length) {
    ui.initialized = true;
    for (const m of models) {
      if (m.installed) ui.selectedIds.add(m.id);
    }
    if (ui.selectedIds.size === 0 && store.state?.model?.id && validIds.has(store.state.model.id)) {
      ui.selectedIds.add(store.state.model.id);
    }
  }
}

function renderSetupPanel(s, b) {
  const models = b.available_models || [];
  syncSelection(models);
  const running = Boolean(b.running);
  const selectedList = models.filter((m) => ui.selectedIds.has(m.id)).map((m) => m.id);

  const inputEl = h("input", {
    type: "text",
    value: b.input_file || "",
    placeholder: t("model_dialog.bench_input_label", "Test audio file"),
    "aria-label": t("model_dialog.bench_input_label", "Test audio file"),
    disabled: running,
    onchange: () => {
      const val = inputEl.value.trim();
      if (val) void act("bench_set_input", val);
    },
  });

  const modelRows = models.length
    ? models.map((m) => {
        const checked = ui.selectedIds.has(m.id);
        const cb = h("input", {
          type: "checkbox",
          checked,
          disabled: running,
          onchange: () => {
            if (cb.checked) ui.selectedIds.add(m.id);
            else ui.selectedIds.delete(m.id);
            rerender();
          },
        });
        return h(
          "label",
          { class: `bench-model-item ${checked ? "sel" : ""}` },
          cb,
          h("span", { class: "bench-model-main" }, h("b", {}, m.name), h("small", {}, `${m.architecture} · ${m.stems.join(", ")}`)),
          h("span", { class: m.installed ? "st-ok" : "dim" }, m.installed ? "●" : "○"),
        );
      })
    : [h("div", { class: "empty" }, "—")];

  const pr = b.progress;
  let progressEl = null;
  if (!running) ui.progressHigh = 0;
  if (running && pr) {
    const activeJob = (s?.queue?.jobs || []).find((j) => ["Processing", "Preparing", "Pending"].includes(j.status));
    const jf = activeJob && Number.isFinite(Number(activeJob.progress)) ? Math.max(0, Math.min(1, Number(activeJob.progress))) : 0;
    const phase = activeJob?.phase || "";
    const subFrac = phase === "Separating" ? 0.1 + 0.8 * jf : phase === "Exporting" ? 0.9 + 0.08 * jf : phase === "Finished" ? 0.99 : 0.05;
    const passBase = !b.warmup ? 0 : pr.stage === "measure" ? 0.5 : 0;
    const passSpan = b.warmup ? 0.5 : 1;
    const rawFrac = pr.total > 0 ? Math.max(0.03, Math.min(1, (pr.index + passBase + passSpan * subFrac) / pr.total)) : 0;
    const frac = Math.max(ui.progressHigh, rawFrac);
    ui.progressHigh = frac;
    const stageText = pr.stage === "warmup" ? t("model_dialog.bench_stage_warmup", "warmup") : t("model_dialog.bench_stage_measure", "measuring");
    const statusText = t("model_dialog.bench_status_fmt", "{idx}/{total}  {model}: {stage}", {
      idx: pr.index + 1,
      total: pr.total,
      model: pr.model_name,
      stage: stageText,
    });
    progressEl = meter(statusText, `${Math.round(frac * 100)}%`, frac, "solid");
  } else if (b.error) {
    progressEl = h("div", { class: "st-err", style: { fontSize: "11px" } }, b.error);
  }

  return panel(
    {
      title: t("web.panel_bench_setup", "Setup"),
      sub: t("web.panel_bench_setup_sub", "test audio & models"),
      cls: "bench-setup",
      live: running,
    },
    h("div", { class: "mini" }, t("model_dialog.bench_input_label", "Test audio file")),
    h(
      "div",
      { class: "lab-file-row" },
      inputEl,
      h("button", { type: "button", class: "sm", disabled: running, onclick: () => act("bench_pick_input") }, t("web.btn_browse", "Browse")),
    ),
    toggle(ui.warmup, (v) => { ui.warmup = v; }, t("model_dialog.bench_warmup", "Warmup pass (exclude cold-start compile/cache overhead)")),
    toggle(ui.keepOutputs, (v) => { ui.keepOutputs = v; }, t("model_dialog.bench_keep_outputs", "Keep separated outputs for A/B listening in Mixer")),
    h(
      "div",
      { class: "btnrow", style: { alignItems: "center", justifyContent: "space-between", marginTop: "4px" } },
      h("span", { class: "mini", style: { margin: "0" } }, `${t("web.bench_models_label", "Models")} (${selectedList.length}/${models.length})`),
      h(
        "div",
        { class: "btnrow", style: { marginTop: "0" } },
        h(
          "button",
          {
            type: "button",
            class: "sm ghost",
            disabled: running,
            onclick: () => {
              ui.selectedIds = new Set(models.filter((m) => m.installed).map((m) => m.id));
              rerender();
            },
          },
          t("web.bench_select_installed", "Installed"),
        ),
        h(
          "button",
          {
            type: "button",
            class: "sm ghost",
            disabled: running,
            onclick: () => {
              ui.selectedIds = new Set(models.map((m) => m.id));
              rerender();
            },
          },
          t("web.bench_select_all", "All"),
        ),
        h(
          "button",
          {
            type: "button",
            class: "sm ghost",
            disabled: running,
            onclick: () => {
              ui.selectedIds.clear();
              rerender();
            },
          },
          t("web.bench_clear_selection", "Clear"),
        ),
      ),
    ),
    h("div", { class: "bench-models" }, ...modelRows),
    progressEl,
    h(
      "div",
      { class: "btnrow", style: { marginTop: "auto" } },
      running
        ? h("button", { type: "button", class: "stop", style: { flex: "1" }, onclick: () => act("bench_cancel") }, `■ ${t("model_dialog.bench_cancel", "Cancel")}`)
        : h(
            "button",
            {
              type: "button",
              class: "primary",
              style: { flex: "1" },
              disabled: selectedList.length === 0,
              onclick: async () => {
                const chosen = inputEl.value.trim() || null;
                await act("bench_run", selectedList, chosen, ui.warmup, ui.keepOutputs);
              },
            },
            `▶ ${t("model_dialog.bench_run", "Run Benchmark")}`,
          ),
    ),
  );
}

function renderResultsPanel(b) {
  const outcomes = b.outcomes || [];
  const body = outcomes.length
    ? h(
        "div",
        { class: "bench-tbl-wrap" },
        h(
          "table",
          { class: "bench-tbl" },
          h(
            "thead",
            {},
            h(
              "tr",
              {},
              h("th", {}, t("model_dialog.bench_col_model", "Model")),
              h("th", {}, t("model_dialog.bench_col_device", "Device / Precision")),
              h("th", {}, t("model_dialog.bench_col_time", "Time")),
              h("th", {}, t("model_dialog.bench_col_rtf", "RTF (x)")),
              h("th", {}, t("model_dialog.bench_col_vram", "Peak VRAM")),
              h("th", {}, t("model_dialog.bench_col_ram", "Peak RAM")),
              h("th", {}, t("model_dialog.bench_col_load", "Load")),
              h("th", {}, t("model_dialog.bench_col_status", "Status")),
              h("th", {}, ""),
            ),
          ),
          h(
            "tbody",
            {},
            outcomes.map((o) => {
              const ok = o.status === "ok";
              return h(
                "tr",
                {},
                h("td", { class: "mcol", title: o.model_name }, o.model_name),
                h("td", {}, fmtDevPrec(o)),
                h("td", {}, fmtSec(o.processing_time_sec, 2)),
                h("td", {}, o.rtf != null ? `${Number(o.rtf).toFixed(2)}x` : "—"),
                h("td", {}, fmtNum(o.peak_vram_gb, " GB", 2)),
                h("td", {}, fmtNum(o.peak_ram_gb, " GB", 2)),
                h("td", {}, fmtSec(o.load_time_sec, 2)),
                h("td", { class: ok ? "st-ok" : "st-err", title: o.error || "" }, ok ? t("model_dialog.bench_ok", "OK") : o.error || "Error"),
                h(
                  "td",
                  { style: { textAlign: "right" } },
                  o.has_manifest
                    ? h(
                        "button",
                        {
                          type: "button",
                          class: "sm ghost",
                          title: t("model_dialog.bench_open_mixer", "Open Selected in Mixer (A/B)"),
                          onclick: async () => {
                            const res = await act("bench_open_in_mixer", o.model_id);
                            if (res) window.__bsrNav?.("mixer");
                          },
                        },
                        `🎧 ${t("web.bench_ab_btn", "A/B")}`,
                      )
                    : null,
                ),
              );
            }),
          ),
        ),
      )
    : h("div", { class: "empty" }, t("web.bench_empty_outcomes", "Select one or more models and run a benchmark to compare speed and memory."));

  return panel(
    {
      title: t("web.panel_bench_results", "Results"),
      sub: t("web.panel_bench_results_sub", "live comparison"),
      tools: outcomes.length ? [h("span", { class: "dim", style: { fontSize: "10px" } }, String(outcomes.length))] : [],
    },
    body,
    h("div", { class: "bench-note" }, t("model_dialog.bench_note", "RTF = audio duration / processing time. Measured peak VRAM updates compatibility badges across the catalog.")),
  );
}

function renderHistoryPanel(b) {
  const history = b.history || [];
  const running = Boolean(b.running);
  const body = history.length
    ? h(
        "div",
        { class: "bench-tbl-wrap" },
        h(
          "table",
          { class: "bench-tbl" },
          h(
            "thead",
            {},
            h(
              "tr",
              {},
              h("th", {}, t("model_dialog.bench_col_model", "Model")),
              h("th", {}, t("model_dialog.bench_col_device", "Device / Precision")),
              h("th", {}, t("model_dialog.bench_col_time", "Time")),
              h("th", {}, t("model_dialog.bench_col_rtf", "RTF (x)")),
              h("th", {}, t("model_dialog.bench_col_vram", "Peak VRAM")),
              h("th", {}, t("model_dialog.bench_col_ram", "Peak RAM")),
              h("th", {}, t("model_dialog.bench_col_load", "Load")),
            ),
          ),
          h(
            "tbody",
            {},
            history.map((r) =>
              h(
                "tr",
                { title: r.created_at || "" },
                h("td", { class: "mcol", title: `${r.model_name} (${r.preset_id})` }, r.model_name),
                h("td", {}, fmtDevPrec(r)),
                h("td", {}, fmtSec(r.processing_time_sec, 2)),
                h("td", {}, r.rtf != null ? `${Number(r.rtf).toFixed(2)}x` : "—"),
                h("td", {}, fmtNum(r.peak_vram_gb, " GB", 2)),
                h("td", {}, fmtNum(r.peak_ram_gb, " GB", 2)),
                h("td", {}, fmtSec(r.load_time_sec, 2)),
              ),
            ),
          ),
        ),
      )
    : h("div", { class: "empty" }, t("web.bench_empty_history", "No saved benchmark measurements yet."));

  return panel(
    {
      title: t("web.panel_bench_history", "History"),
      sub: t("web.panel_bench_history_sub", "saved runs"),
      tools: history.length
        ? [
            h(
              "button",
              {
                type: "button",
                class: "sm ghost",
                disabled: running,
                onclick: async () => {
                  const res = await act("bench_clear_history");
                  if (res) toast(t("web.saved", "Saved"));
                },
              },
              t("web.bench_clear_history", "Clear history"),
            ),
          ]
        : [],
    },
    body,
  );
}

export function renderBench(root, s) {
  const b = benchState(s);
  mount(root, renderSetupPanel(s, b), renderResultsPanel(b), renderHistoryPanel(b));
}
