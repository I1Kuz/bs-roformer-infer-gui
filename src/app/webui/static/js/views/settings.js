// SETTINGS page and placeholders for sections still served by the Tk UI.

import { act } from "../actions.js";
import { h, mount, panel, select, toggle } from "../dom.js";
import { t } from "../store.js";

const LABELS = {
  model_native: "Model native",
  source: "Source",
  new_run_dir: "New run folder",
  skip_if_compatible: "Skip if compatible",
  warn_only: "Warn only",
  linear_attenuate: "Attenuate",
  auto: "Auto",
  cuda: "CUDA",
  cpu: "CPU",
  huggingface: "Hugging Face",
  modelscope: "ModelScope",
};
const opt = (v) => ({ value: v, label: LABELS[v] || v });

function setRow(label, control) {
  return h("div", { class: "row" }, h("span", {}, label.replace(/:$/, "")), control);
}

export function renderSettings(root, s) {
  if (!s) return;
  const st = s.settings;
  const set = (patch) => act("update_settings", patch);
  const vram = h("input", { type: "number", min: 0, max: 256, step: 0.5, value: st.vram_limit, "aria-label": "VRAM limit" });
  vram.addEventListener("change", () => set({ vram_limit: Number(vram.value) || 0 }));

  const animOn = localStorage.getItem("bsr.anim") !== "off";

  mount(root,
    panel({ title: t("web.section_general", "General") },
      setRow(t("settings.language", "Language"), select(s.language, s.languages.map((l) => ({ value: l.code, label: l.label })), async (v) => {
        await set({ language: v });
        window.__bsrReloadTranslations?.();
      })),
      setRow(t("web.animations", "Animations"), toggle(animOn, (v) => {
        localStorage.setItem("bsr.anim", v ? "on" : "off");
        document.body.classList.toggle("no-anim", !v);
      })),
    ),
    panel({ title: t("web.section_processing", "Processing") },
      setRow(t("settings.device", "Device"), select(st.device, s.choices.device.map(opt), (v) => set({ device: v }))),
      setRow(t("settings.vram_limit", "VRAM limit (GB, 0 = auto)"), vram),
      setRow(t("settings.precision", "Precision"), select(s.choices.precision.includes(st.precision) ? st.precision : "auto", s.choices.precision.map(opt), (v) => set({ precision: v }))),
    ),
    panel({ title: t("web.section_output", "Output") },
      setRow(t("settings.export_format", "Format"), select(st.export_format, s.choices.export_format, (v) => set({ export_format: v }))),
      setRow(t("settings.sample_rate_mode", "Sample rate"), select(st.sample_rate_mode, s.choices.sample_rate_mode.map(opt), (v) => set({ sample_rate_mode: v }))),
      setRow(t("settings.conflict_policy", "If output exists"), select(st.conflict_policy, s.choices.conflict_policy.map(opt), (v) => set({ conflict_policy: v }))),
      setRow(t("settings.clipping_policy", "Clipping"), select(st.clipping_policy, s.choices.clipping_policy.map(opt), (v) => set({ clipping_policy: v }))),
    ),
    panel({ title: t("web.section_network", "Network") },
      setRow(t("settings.offline_mode", "Offline mode"), toggle(st.offline_mode, (v) => set({ offline_mode: v }))),
      setRow(t("settings.download_mirror", "Download mirror"), select(st.download_mirror, s.choices.download_mirror.map(opt), (v) => set({ download_mirror: v }))),
    ),
  );
}

export function renderPlaceholder(root, title) {
  mount(root,
    panel({ title, sub: "legacy" },
      h("p", {}, t("web.legacy_hint", "This section is still available in the classic interface: start with --ui=tk.")),
    ),
  );
}
