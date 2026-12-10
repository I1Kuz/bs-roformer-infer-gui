// LAB page: TRACK ANALYZER & QUICK DSP | CHAIN PIPELINE BUILDER | RUNNER & RESULTS.

import { act } from "../actions.js";
import { closeModal, h, meter, mount, panel, row, select, showModal, toast, toggle } from "../dom.js";
import { notify, store, t } from "../store.js";
import { navigate } from "../main.js";

const ui = {
  presetId: null,
  steps: [],
  validation: null,
  quickDsp: { trim: false, norm: true, normLufs: "-14.0", hp: false, hpHz: "80", gate: false, gateDb: "-45" },
};

function labState(s) {
  return s?.lab || {
    analyzing: false, analysis_file: "", report: null, dsp_running: false,
    chain_running: false, chain_progress: null, chain_results: [],
    lab_batch_by_stage: true, lab_keep_intermediate: false,
    dsp_operations: ["trim_silence", "loudness_normalize", "highpass", "noise_gate"],
  };
}

export async function loadChains() {
  const data = await act("lab_list_chains");
  if (data) store.chainsData = data;
  return data;
}

function rerender() {
  const root = document.getElementById("page-lab");
  if (root && store.state) renderLab(root, store.state);
}

async function revalidateCurrent() {
  if (!ui.steps.length) {
    ui.validation = { valid: false, errors: ["Chain has no steps"], warnings: [], missing_model_ids: [], step_statuses: [] };
    return;
  }
  const preset = (store.chainsData?.chains || []).find((c) => c.id === ui.presetId);
  const spec = buildSpecPayload(preset?.id || "custom_chain", preset?.name || "Custom Chain");
  const res = await act("lab_validate_chain", spec);
  if (res) ui.validation = res;
}

function buildSpecPayload(id, name) {
  const ls = labState(store.state);
  return {
    schema_version: 1,
    id,
    name,
    description: "",
    keep_intermediate: Boolean(ls.lab_keep_intermediate),
    batch_by_stage: Boolean(ls.lab_batch_by_stage),
    export_format: store.state?.settings?.export_format || "WAV 24-bit",
    clipping_policy: "linear_attenuate",
    sample_rate_mode: "source",
    steps: ui.steps,
  };
}

function nextStepId(prefix) {
  const used = new Set(ui.steps.map((s) => s.step_id));
  let idx = ui.steps.length + 1;
  while (used.has(`${prefix}_${idx}`)) idx++;
  return `${prefix}_${idx}`;
}

function openAddModelModal() {
  const models = store.chainsData?.available_models || [];
  if (!models.length) {
    toast("No models in catalog", "error");
    return;
  }
  let chosenModelId = models[0].id;
  const stemSel = h("select", {});
  const fillStems = () => {
    const m = models.find((x) => x.id === chosenModelId) || models[0];
    const outs = [...(m.stems || []), ...(m.derived || [])];
    stemSel.replaceChildren(...outs.map((st) => h("option", { value: st }, st)));
  };
  fillStems();

  const modelSel = select(
    chosenModelId,
    models.map((m) => ({ value: m.id, label: `${m.name} [${m.installed ? "✓" : "↓"}]` })),
    (v) => { chosenModelId = v; fillStems(); },
  );

  showModal({
    title: t("lab.btn_add_model", "+ AI Model Step"),
    sub: "separate step",
    body: [
      h("div", { class: "row" }, h("span", {}, "Model"), modelSel),
      h("div", { class: "row" }, h("span", {}, "Output Stem"), stemSel),
    ],
    actions: [
      h("button", { type: "button", class: "ghost", onclick: closeModal }, t("web.modal_cancel", "Cancel")),
      h("button", {
        type: "button", class: "primary",
        onclick: async () => {
          ui.steps.push({ kind: "separate", step_id: nextStepId("sep"), model_id: chosenModelId, stem_selector: stemSel.value });
          closeModal();
          await revalidateCurrent();
          rerender();
        },
      }, t("web.modal_confirm", "Add step")),
    ],
  });
}

function openAddDspModal() {
  const ops = labState(store.state).dsp_operations;
  let op = ops[1] || ops[0];
  const p1Input = h("input", { type: "number", step: "0.5", value: "-14.0" });
  const p2Input = h("input", { type: "number", step: "0.5", value: "-1.0" });
  const p1Lbl = h("span", {}, "Target LUFS");
  const p2Lbl = h("span", {}, "True Peak Ceiling");

  const syncDefaults = () => {
    if (op === "trim_silence") { p1Lbl.textContent = "Threshold (dBFS)"; p1Input.value = "-50.0"; p2Lbl.textContent = "Pad (ms)"; p2Input.value = "50"; }
    else if (op === "loudness_normalize") { p1Lbl.textContent = "Target LUFS"; p1Input.value = "-14.0"; p2Lbl.textContent = "True Peak Ceiling"; p2Input.value = "-1.0"; }
    else if (op === "highpass") { p1Lbl.textContent = "Cutoff (Hz)"; p1Input.value = "80"; p2Lbl.textContent = "Remove DC (1/0)"; p2Input.value = "1"; }
    else { p1Lbl.textContent = "Threshold (dBFS)"; p1Input.value = "-45"; p2Lbl.textContent = "Range (dB)"; p2Input.value = "-24"; }
  };

  showModal({
    title: t("lab.btn_add_dsp", "+ DSP Step"),
    sub: "cpu dsp",
    body: [
      h("div", { class: "row" }, h("span", {}, "Operation"), select(op, ops, (v) => { op = v; syncDefaults(); })),
      h("div", { class: "row" }, p1Lbl, p1Input),
      h("div", { class: "row" }, p2Lbl, p2Input),
    ],
    actions: [
      h("button", { type: "button", class: "ghost", onclick: closeModal }, t("web.modal_cancel", "Cancel")),
      h("button", {
        type: "button", class: "primary",
        onclick: async () => {
          const v1 = Number(p1Input.value);
          const v2 = Number(p2Input.value);
          let params;
          if (op === "trim_silence") params = { threshold_db: v1, pad_ms: v2, fade_ms: 15, mode: "both" };
          else if (op === "loudness_normalize") params = { target_lufs: v1, true_peak_ceiling_dbtp: v2 };
          else if (op === "highpass") params = { cutoff_hz: v1, remove_dc: Boolean(v2) };
          else params = { threshold_db: v1, range_db: v2, attack_ms: 5, release_ms: 80 };
          const step = { kind: "dsp", step_id: nextStepId("dsp"), dsp: { operation: op, params } };
          ui.steps.push(step);
          const preset = (store.chainsData?.chains || []).find((c) => c.id === ui.presetId);
          const spec = buildSpecPayload(preset?.id || "custom_chain", preset?.name || "Custom Chain");
          const check = await act("lab_validate_chain", spec);
          if (!check) { ui.steps.pop(); return; }
          ui.validation = check;
          closeModal();
          rerender();
        },
      }, t("web.modal_confirm", "Add step")),
    ],
  });
}

function openSavePresetModal() {
  const nameInput = h("input", { type: "text", placeholder: "My Vocal Chain" });
  showModal({
    title: t("lab.save_preset_title", "Save Chain Preset"),
    sub: "user_chains",
    body: [h("div", { class: "row" }, h("span", {}, t("lab.save_preset_prompt", "Preset name")), nameInput)],
    actions: [
      h("button", { type: "button", class: "ghost", onclick: closeModal }, t("web.modal_cancel", "Cancel")),
      h("button", {
        type: "button", class: "primary",
        onclick: async () => {
          const name = nameInput.value.trim();
          if (!name) return;
          const slug = name.toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/^_+|_+$/g, "") || "custom";
          const cid = `user_${slug}`;
          const saved = await act("lab_save_chain", buildSpecPayload(cid, name));
          if (saved) {
            store.chainsData = saved;
            ui.presetId = cid;
            closeModal();
            rerender();
          }
        },
      }, t("lab.btn_save_preset", "Save")),
    ],
  });
  nameInput.focus();
}

function analyzerPanel(s, ls) {
  const r = ls.report;
  const pathInput = h("input", {
    type: "text", value: ls.analysis_file || "",
    placeholder: t("lab.no_analysis", "Choose an audio file or analyze from queue"),
    "aria-label": t("lab.track_lbl", "Audio File"),
  });
  const lufsFrac = r ? Math.max(0, Math.min(1, (r.integrated_lufs + 48) / 48)) : 0;
  const tpFrac = r ? Math.max(0, Math.min(1, (r.true_peak_dbtp + 24) / 24)) : 0;

  const warnText = {
    clipping: r ? t("lab.warn_clipping_fmt", "Clipping ({count})", { count: r.clipped_samples }) : "Clipping",
    dc_offset: t("lab.warn_dc", "DC offset"),
    edge_silence: t("lab.warn_silence", "Edge silence"),
  };

  const quick = ui.quickDsp;
  const lufsIn = h("input", { type: "number", step: "0.5", value: quick.normLufs, onchange: () => { quick.normLufs = lufsIn.value; } });
  const hpIn = h("input", { type: "number", step: "5", value: quick.hpHz, onchange: () => { quick.hpHz = hpIn.value; } });
  const gateIn = h("input", { type: "number", step: "1", value: quick.gateDb, onchange: () => { quick.gateDb = gateIn.value; } });

  return panel({
    title: t("web.panel_analysis", "Analyzer"),
    sub: t("web.panel_analysis_sub", "loudness & tonal metrics"),
    live: Boolean(ls.analyzing),
  },
    h("div", { class: "lab-file-row" },
      pathInput,
      h("button", { type: "button", onclick: () => act("lab_pick_and_analyze") }, t("web.btn_browse", "Browse")),
      h("button", {
        type: "button", class: "primary", disabled: Boolean(ls.analyzing),
        onclick: () => act("lab_analyze", pathInput.value.trim()),
      }, ls.analyzing ? "…" : t("lab.btn_analyze", "Analyze")),
    ),
    ls.analysis_error ? h("div", { class: "st-err" }, ls.analysis_error) : null,
    r
      ? [
          meter(t("web.lufs_label", "Integrated LUFS"), `${r.integrated_lufs.toFixed(1)} LUFS`, lufsFrac, r.integrated_lufs > -8 ? "warn" : "solid"),
          meter(t("web.true_peak_label", "True Peak"), `${r.true_peak_dbtp.toFixed(2)} dBTP`, tpFrac, r.true_peak_dbtp > -0.1 ? "warn" : "solid"),
          row(t("web.lra_label", "LRA"), `${r.lra_lu.toFixed(1)} LU`),
          row(t("web.rms_label", "RMS"), `${r.rms_dbfs.toFixed(1)} dBFS`),
          row(t("web.bpm_label", "Tempo"), `${r.bpm.toFixed(1)}${r.bpm_uncertain ? " ?" : ""} BPM`),
          row(t("web.key_label", "Key"), `${r.musical_key} (${r.camelot_key})`),
          row(t("web.silence_label", "Silence"), `${r.leading_silence_sec.toFixed(2)}s / ${r.trailing_silence_sec.toFixed(2)}s`),
          (r.warnings || []).length
            ? h("div", { class: "lab-warns" }, r.warnings.map((w) => h("span", { class: "tag warn" }, warnText[w] || w)))
            : h("div", { class: "lab-warns" }, h("span", { class: "tag" }, "✓ Clean dynamics")),
        ]
      : h("div", { class: "empty" }, t("lab.no_analysis", "Select an audio file or click 🔬 in Queue.")),
    h("div", { class: "mini" }, t("lab.dsp_frame", "Quick DSP Fixes")),
    h("div", { class: "lab-dsp-grid" },
      h("div", { class: "lab-dsp-row" }, toggle(quick.trim, (v) => { quick.trim = v; }, t("lab.chk_trim", "Trim Silence"))),
      h("div", { class: "lab-dsp-row" }, toggle(quick.norm, (v) => { quick.norm = v; }, t("lab.chk_norm", "Normalize LUFS")), lufsIn),
      h("div", { class: "lab-dsp-row" }, toggle(quick.hp, (v) => { quick.hp = v; }, t("lab.chk_hp", "High-pass Hz")), hpIn),
      h("div", { class: "lab-dsp-row" }, toggle(quick.gate, (v) => { quick.gate = v; }, t("lab.chk_gate", "Noise Gate dB")), gateIn),
      h("button", {
        type: "button", disabled: Boolean(ls.dsp_running || !pathInput.value.trim()),
        onclick: async () => {
          const steps = [];
          if (quick.trim) steps.push({ operation: "trim_silence", params: { threshold_db: -50, pad_ms: 50, fade_ms: 15, mode: "both" } });
          if (quick.hp) steps.push({ operation: "highpass", params: { cutoff_hz: Number(hpIn.value), remove_dc: true } });
          if (quick.gate) steps.push({ operation: "noise_gate", params: { threshold_db: Number(gateIn.value), range_db: -24, attack_ms: 5, release_ms: 80 } });
          if (quick.norm) steps.push({ operation: "loudness_normalize", params: { target_lufs: Number(lufsIn.value), true_peak_ceiling_dbtp: -1.0 } });
          const out = await act("lab_run_quick_dsp", pathInput.value.trim(), steps, true);
          if (out) navigate("mixer");
        },
      }, ls.dsp_running ? t("lab.dsp_running", "Applying...") : t("lab.btn_apply_dsp", "Apply & Open in A/B Mixer")),
    ),
  );
}

function pipelinePanel() {
  const cdata = store.chainsData;
  if (!cdata) {
    void loadChains().then(() => store.page === "lab" && rerender());
    return panel({ title: t("web.panel_chain", "Pipeline"), sub: t("web.panel_chain_sub", "multi-step builder") }, h("div", { class: "empty" }, "…"));
  }
  const chains = cdata.chains || [];
  if (!ui.presetId && chains.length) {
    ui.presetId = chains[0].id;
    ui.steps = structuredClone(chains[0].steps || []);
    ui.validation = chains[0].validation || null;
  }
  const activePreset = chains.find((c) => c.id === ui.presetId) || null;
  const val = ui.validation || { valid: true, errors: [], warnings: [], missing_model_ids: [], step_statuses: [] };

  const presetOpts = chains.map((c) => ({
    value: c.id,
    label: c.builtin ? c.name : `${c.name} (${t("web.chain_custom_badge", "Custom")})`,
  }));

  const stepRows = ui.steps.map((step, i) => {
    const st = (val.step_statuses || [])[i];
    const statusCls = st?.status === "invalid" ? "invalid" : st?.status === "missing" ? "missing" : "";
    const statusTag = st?.status === "invalid"
      ? h("span", { class: "tag warn st-err" }, t("lab.status_invalid", "Invalid"))
      : st?.status === "missing"
        ? h("span", { class: "tag warn" }, t("lab.status_missing", "Missing"))
        : h("span", { class: "tag" }, t("lab.status_ready", "Ready"));
    const title = st?.display_target || (step.kind === "separate" ? step.model_id : step.dsp?.operation);
    const desc = step.kind === "separate"
      ? `stem=${step.stem_selector}`
      : Object.entries(step.dsp?.params || {}).map(([k, v]) => `${k}=${v}`).join(", ");

    return h("div", { class: `lab-step ${statusCls}` },
      h("div", { class: "lab-step-top" },
        h("span", { class: "lab-step-idx" }, String(i + 1).padStart(2, "0")),
        h("span", { class: `lab-step-kind ${step.kind}` }, step.kind === "separate" ? "AI" : "DSP"),
        h("div", { class: "lab-step-main" }, h("b", { title }, title), h("small", { title: desc }, desc)),
        statusTag,
        h("button", {
          type: "button", class: "icon", disabled: i === 0,
          onclick: async () => {
            [ui.steps[i - 1], ui.steps[i]] = [ui.steps[i], ui.steps[i - 1]];
            await revalidateCurrent();
            rerender();
          },
        }, "↑"),
        h("button", {
          type: "button", class: "icon", disabled: i === ui.steps.length - 1,
          onclick: async () => {
            [ui.steps[i], ui.steps[i + 1]] = [ui.steps[i + 1], ui.steps[i]];
            await revalidateCurrent();
            rerender();
          },
        }, "↓"),
        h("button", {
          type: "button", class: "icon danger",
          onclick: async () => {
            ui.steps.splice(i, 1);
            await revalidateCurrent();
            rerender();
          },
        }, "✕"),
      ),
      st?.error ? h("div", { class: "lab-step-err" }, st.error) : null,
    );
  });

  return panel({
    title: t("web.panel_chain", "Pipeline"),
    sub: t("web.panel_chain_sub", "multi-step builder"),
  },
    h("div", { class: "lab-preset-row" },
      select(ui.presetId || "", presetOpts, (id) => {
        const chosen = chains.find((c) => c.id === id);
        if (!chosen) return;
        ui.presetId = chosen.id;
        ui.steps = structuredClone(chosen.steps || []);
        ui.validation = chosen.validation || null;
        rerender();
      }),
      h("button", { type: "button", onclick: openSavePresetModal }, t("lab.btn_save_preset", "Save...")),
      h("button", {
        type: "button", class: "danger", disabled: !activePreset || activePreset.builtin,
        onclick: async () => {
          if (!activePreset || activePreset.builtin) return;
          const res = await act("lab_delete_chain", activePreset.id);
          if (res) {
            store.chainsData = res;
            ui.presetId = res.chains?.[0]?.id || null;
            ui.steps = structuredClone(res.chains?.[0]?.steps || []);
            ui.validation = res.chains?.[0]?.validation || null;
            rerender();
          }
        },
      }, t("lab.btn_delete_preset", "Delete")),
    ),
    activePreset?.description ? h("div", { class: "dim", style: { marginBottom: "8px", fontSize: "11px" } }, activePreset.description) : null,
    h("div", { class: "lab-steps" }, stepRows.length ? stepRows : h("div", { class: "empty" }, "Add steps below")),
    h("div", { class: "btnrow" },
      h("button", { type: "button", onclick: openAddModelModal }, t("lab.btn_add_model", "+ AI Model Step")),
      h("button", { type: "button", onclick: openAddDspModal }, t("lab.btn_add_dsp", "+ DSP Step")),
      h("button", { type: "button", class: "ghost", onclick: async () => { await revalidateCurrent(); rerender(); } }, t("web.btn_validate_chain", "Validate")),
      (val.missing_model_ids || []).length
        ? h("button", {
            type: "button", class: "primary",
            onclick: () => act("download_models", val.missing_model_ids),
          }, `${t("lab.btn_download_missing", "Download Missing")} (${val.missing_model_ids.length})`)
        : null,
    ),
    (val.errors || []).length && !ui.steps.length ? h("div", { class: "st-err", style: { marginTop: "6px" } }, val.errors[0]) : null,
  );
}

function runnerPanel(s, ls) {
  const prog = ls.chain_progress;
  const activePreset = (store.chainsData?.chains || []).find((c) => c.id === ui.presetId);
  const currentSpec = () => buildSpecPayload(activePreset?.id || "custom_chain", activePreset?.name || "Custom Chain");

  const frac = prog && prog.total_steps > 0
    ? ((prog.step_index + (prog.track_index / Math.max(1, prog.total_tracks))) / prog.total_steps)
    : 0;

  return panel({
    title: t("web.panel_lab_run", "Execute"),
    sub: t("web.panel_lab_run_sub", "runner & results"),
    live: Boolean(ls.chain_running),
  },
    h("div", { class: "row" },
      h("span", {}, t("lab.chk_stage_by_stage", "Stage-by-Stage")),
      toggle(Boolean(ls.lab_batch_by_stage), (v) => act("lab_update_settings", v, null)),
    ),
    h("div", { class: "row" },
      h("span", {}, t("lab.chk_keep_intermediate", "Keep intermediates")),
      toggle(Boolean(ls.lab_keep_intermediate), (v) => act("lab_update_settings", null, v)),
    ),
    h("div", { class: "btnrow" },
      h("button", {
        type: "button", class: "primary", style: { flex: "1" },
        disabled: Boolean(ls.chain_running || !ui.steps.length),
        onclick: () => act("lab_run_chain", currentSpec(), ls.analysis_file ? [ls.analysis_file] : null, ls.lab_batch_by_stage, ls.lab_keep_intermediate),
      }, t("lab.btn_run_file", "Run on File")),
      h("button", {
        type: "button", style: { flex: "1" },
        disabled: Boolean(ls.chain_running || !ui.steps.length),
        onclick: () => act("lab_pick_folder_and_run_chain", currentSpec(), ls.lab_batch_by_stage, ls.lab_keep_intermediate),
      }, t("lab.btn_run_folder", "Run Folder...")),
    ),
    ls.chain_running
      ? h("div", { style: { marginTop: "8px" } },
          meter(prog ? `Step ${prog.step_index + 1}/${prog.total_steps} · Track ${prog.track_index + 1}/${prog.total_tracks}` : "Running", "", frac, "solid"),
          h("div", { class: "mini" }, prog?.message || "…"),
          h("button", { type: "button", class: "danger", style: { width: "100%", marginTop: "6px" }, onclick: () => act("lab_cancel") }, t("lab.btn_cancel_chain", "Cancel Chain")),
        )
      : null,
    ls.chain_error ? h("div", { class: "st-err", style: { marginTop: "8px" } }, ls.chain_error) : null,
    (ls.chain_results || []).length
      ? [
          h("div", { class: "mini" }, `${ls.chain_name || "Output"} (${ls.chain_results.length})`),
          ...ls.chain_results.map((r, idx) => h("div", { class: "lab-result-item" },
            h("b", { title: r.final_output }, `${r.input_name} → ${r.output_name}`),
            h("div", { class: "btnrow", style: { marginTop: "4px" } },
              h("button", {
                type: "button", class: "primary",
                onclick: async () => { if (await act("lab_open_result_in_mixer", idx)) navigate("mixer"); },
              }, t("lab.btn_open_result_mixer", "Open in A/B Mixer")),
            ),
          )),
        ]
      : null,
  );
}

export function renderLab(root, s) {
  if (!s) return;
  const ls = labState(s);
  mount(root, analyzerPanel(s, ls), pipelinePanel(), runnerPanel(s, ls));
}
