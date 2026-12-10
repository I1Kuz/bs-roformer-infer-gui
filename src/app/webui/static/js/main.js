// Entry: connect to backend, boot overlay, navigation, event bus, rendering.

import { connect, call } from "./api.js";
import { act, refreshState } from "./actions.js";
import { closeMenu, closeModal, h, hasOpenModal, toast } from "./dom.js";
import { notify, store, subscribe, t, updateJob } from "./store.js";
import { renderBench } from "./views/bench.js";
import { loadChains, renderLab } from "./views/lab.js";
import { renderMixer, toggleMixerPlay } from "./views/mixer.js";
import { loadModels, onAddonEvent, onVerifyEvent, renderModels } from "./views/models.js";
import { onDropped, renderSeparate } from "./views/separate.js";
import { renderPlaceholder, renderSettings } from "./views/settings.js";
import { renderDock, renderFoot, renderRail } from "./views/shell.js";

const PAGES = [
  { id: "separate", key: "web.nav_separate", fb: "Separate" },
  { id: "mixer", key: "web.nav_mixer", fb: "Mixer" },
  { id: "lab", key: "web.nav_lab", fb: "Lab" },
  { id: "models", key: "web.nav_models", fb: "Models" },
  { id: "bench", key: "web.nav_bench", fb: "Bench" },
  { id: "settings", key: "web.nav_settings", fb: "Settings" },
];

let booted = false;
let firstRender = true;

function renderNav() {
  const nav = document.getElementById("nav");
  nav.replaceChildren(...PAGES.map((p, i) => h("button", {
    type: "button",
    class: `${store.page === p.id ? "on" : ""} ${p.legacy ? "legacy" : ""}`,
    "aria-current": store.page === p.id ? "page" : null,
    onclick: () => navigate(p.id),
  }, t(p.key, p.fb), h("span", { class: "k" }, `F${i + 1}`))));
  document.getElementById("nav-caption").textContent = `» ${t("web.nav_caption", "Global navigator")}`;
  document.getElementById("brand-caption").textContent = t("web.brand_caption", "Stem separation system");
}

function renderPage() {
  const s = store.state;
  for (const p of PAGES) document.getElementById(`page-${p.id}`).classList.toggle("on", p.id === store.page);
  const root = document.getElementById(`page-${store.page}`);
  const page = PAGES.find((p) => p.id === store.page);
  if (store.page === "separate") renderSeparate(root, s, { boot: firstRender });
  else if (store.page === "mixer") renderMixer(root, s);
  else if (store.page === "lab") renderLab(root, s);
  else if (store.page === "models") renderModels(root, s);
  else if (store.page === "bench") renderBench(root, s);
  else if (store.page === "settings") renderSettings(root, s);
  else renderPlaceholder(root, t(page.key, page.fb));
  firstRender = false;
}

function renderChrome() {
  const s = store.state;
  renderRail(document.getElementById("rail"), s);
  renderDock(document.getElementById("dock"), s);
  renderFoot(s);
}

function isEditing() {
  const el = document.activeElement;
  return el && (el.tagName === "INPUT" || el.tagName === "SELECT" || el.tagName === "TEXTAREA");
}

subscribe((what) => {
  if (!store.state) return;
  if (what === "mixer") {
    if (store.page === "mixer") renderMixer(document.getElementById("page-mixer"), store.state);
    return;
  }
  if (what === "lab") {
    if (store.page === "lab" && !isEditing()) renderLab(document.getElementById("page-lab"), store.state);
    return;
  }
  if (what === "bench") {
    if (store.page === "bench" && !isEditing()) renderBench(document.getElementById("page-bench"), store.state);
    return;
  }
  if (what === "queue" || what === "download") {
    renderChrome();
    // Live progress must not clobber a field the user is typing in.
    if (store.page === "separate" && !isEditing()) renderSeparate(document.getElementById("page-separate"), store.state);
    if (store.page === "bench" && store.state.bench?.running && !isEditing()) renderBench(document.getElementById("page-bench"), store.state);
    return;
  }
  renderNav();
  renderPage();
  renderChrome();
});

export function navigate(page) {
  closeMenu();
  if (!PAGES.some((p) => p.id === page)) return;
  store.page = page;
  if (page === "models") void loadModels();
  if (page === "lab") void loadChains();
  if (page === "bench") void act("bench_state");
  notify("all");
}
window.__bsrNav = navigate;

// Python -> JS event batches (EventPump.flush).
window.__bsrEvents = (batch) => {
  let queueChanged = false;
  let stateChanged = false;
  let mixerChanged = false;
  let labChanged = false;
  let benchChanged = false;
  for (const { kind, payload } of batch) {
    if (kind === "boot") {
      document.getElementById("boot-msg").textContent = payload.message;
    } else if (kind === "boot_done") {
      hideBoot();
      if (!payload.ok) toast(t("web.worker_offline", "Worker offline"), "error");
    } else if (kind === "state") {
      store.state = payload;
      stateChanged = true;
    } else if (kind === "job") {
      updateJob(payload.job ?? payload);
      queueChanged = true;
    } else if (kind === "queue" && store.state) {
      store.state.queue = payload;
      queueChanged = true;
    } else if (kind === "mixer" && store.state) {
      store.state.mixer = payload;
      mixerChanged = true;
    } else if (kind === "lab" && store.state) {
      store.state.lab = payload;
      labChanged = true;
    } else if (kind === "bench" && store.state) {
      store.state.bench = payload;
      benchChanged = true;
    } else if (kind === "download" && store.state) {
      store.state.downloads = payload.snapshot;
      if (payload.kind === "done") {
        if (payload.outcome === "ok") toast(`✓ ${payload.model_id}`);
        else if (payload.error) toast(payload.error, "error");
        void loadModels().then(() => store.page === "models" && notify("all"));
        void loadChains().then(() => store.page === "lab" && notify("lab"));
      }
      queueChanged = true;
    } else if (kind === "verify") {
      onVerifyEvent(payload);
    } else if (kind === "addon") {
      onAddonEvent(payload);
    } else if (kind === "dropped") {
      onDropped(payload);
    } else if (kind === "error") {
      toast(payload.message, "error");
    }
  }
  if (stateChanged) notify("all");
  else {
    if (queueChanged) notify("queue");
    if (mixerChanged) notify("mixer");
    if (labChanged) notify("lab");
    if (benchChanged) notify("bench");
  }
};

function hideBoot() {
  if (booted) return;
  booted = true;
  document.getElementById("boot").classList.add("hide");
}

window.__bsrReloadTranslations = async () => {
  try {
    store.tr = await call("get_translations");
  } catch {
    /* keep previous */
  }
  store.models = null;
  store.chainsData = null;
  notify("all");
};

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && closeMenu()) {
    e.preventDefault();
    return;
  }
  if (e.key === "Escape" && hasOpenModal()) {
    e.preventDefault();
    closeModal();
    return;
  }
  if ((e.code === "Space" || e.key === " ") && store.page === "mixer" && !isEditing() && !hasOpenModal()) {
    e.preventDefault();
    void toggleMixerPlay(store.state);
    return;
  }
  const m = /^F([1-6])$/.exec(e.key);
  if (m) {
    e.preventDefault();
    navigate(PAGES[Number(m[1]) - 1].id);
  } else if (e.ctrlKey && e.key === "Enter" && store.state) {
    e.preventDefault();
    void act(store.state.queue.running ? "stop" : "start");
  } else if (e.ctrlKey && e.key.toLowerCase() === "o") {
    e.preventDefault();
    void act("pick_files");
  }
});

// Visual feedback while dragging files over the window (actual paths arrive via Python DOM events).
let dragDepth = 0;
document.addEventListener("dragenter", () => { dragDepth++; document.body.classList.add("dragging"); });
document.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) document.body.classList.remove("dragging"); });
document.addEventListener("drop", () => { dragDepth = 0; document.body.classList.remove("dragging"); });

async function start() {
  if (localStorage.getItem("bsr.anim") === "off") document.body.classList.add("no-anim");
  document.getElementById("boot-skip").addEventListener("click", hideBoot);
  store.preview = await connect();
  try {
    store.tr = await call("get_translations");
  } catch {
    store.tr = {};
  }
  document.documentElement.lang = (await refreshState())?.language || "en";
  if (store.preview || store.state?.worker !== "starting") hideBoot();
  else document.getElementById("boot-msg").textContent = store.state.boot_message || t("web.boot_title", "Initializing");
}

void start();
