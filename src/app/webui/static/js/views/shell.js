// Right telemetry rail and bottom queue dock (visible on every page).

import { act } from "../actions.js";
import { closeModal, h, meter, mount, panel, row, showMenu, showMenuAt, showModal } from "../dom.js";
import { store, t } from "../store.js";

function openHelpModal() {
  const tabs = [
    { id: "quick", label: t("help_dialog.tab_quickstart", "Quickstart"), text: t("help_dialog.quickstart_content", "") },
    { id: "set", label: t("help_dialog.tab_settings", "Settings"), text: t("help_dialog.settings_content", "") },
    { id: "mod", label: t("help_dialog.tab_models", "Models"), text: t("help_dialog.models_content", "") },
    { id: "about", label: t("help_dialog.tab_about", "About"), text: t("help_dialog.about_content", "") },
  ];
  let active = "quick";
  const pre = h("pre", { class: "help-pre" }, tabs[0].text);
  const tabBtns = tabs.map((tb) =>
    h("button", {
      type: "button",
      class: `sm ${tb.id === active ? "on" : "ghost"}`,
      onclick: () => {
        active = tb.id;
        pre.textContent = tb.text;
        tabBtns.forEach((b, i) => {
          b.className = `sm ${tabs[i].id === active ? "on" : "ghost"}`;
        });
      },
    }, tb.label),
  );
  showModal({
    title: t("help_dialog.title", "Help"),
    sub: t("help_dialog.subtitle", ""),
    body: [h("div", { class: "help-tabs" }, ...tabBtns), pre],
    actions: [
      h("button", { type: "button", class: "ghost", onclick: () => act("open_app_data") }, t("web.btn_open", "Open")),
      h("button", { type: "button", class: "primary", onclick: closeModal }, t("help_dialog.btn_close", "Close")),
    ],
  });
}

function statusClass(job) {
  if (job.status === "Finished") return "st-ok";
  if (job.status === "Failed") return "st-err";
  if (job.status === "Cancelled") return "st-warn";
  if (job.status === "Processing") return "st-run";
  return "";
}

export function renderRail(root, s) {
  if (!s) return;
  const worker = s.worker;
  const led = worker === "online" ? "ok" : worker === "starting" ? "warn" : "err";
  const workerText = worker === "online" ? t("web.worker_online", "Worker online") : worker === "starting" ? t("web.worker_starting", "Starting worker") : t("web.worker_offline", "Worker offline");
  const active = s.queue.jobs.find((j) => j.status === "Processing");
  const dl = s.downloads;
  const limit = s.settings.vram_limit > 0 ? Math.min(s.settings.vram_limit, s.hardware.vram_gb || s.settings.vram_limit) : s.hardware.vram_gb;
  const need = s.model?.vram_estimate_gb || 0;

  mount(root,
    panel({
      title: t("web.panel_system", "System"),
      live: worker === "online",
      tools: [h("button", { type: "button", class: "icon", title: t("web.btn_help", "Help"), onclick: openHelpModal }, "?")],
    },
      h("div", {}, h("span", { class: `led ${led}` }), workerText),
      s.hardware.cuda && limit
        ? meter(`${t("web.vram_label", "VRAM")} · ${s.model ? "model" : ""}`, `${need ? `~${need}` : "?"} / ${limit} GB`, need / limit, need > limit ? "warn" : "")
        : null,
      row(t("web.device_label", "Device"), s.settings.device.toUpperCase()),
      row(t("web.gpu_label", "GPU"), s.hardware.cuda ? s.hardware.gpu.replace(/^NVIDIA (GeForce )?/, "") : "—"),
    ),
    panel({ title: t("web.panel_now", "Now"), live: Boolean(active) },
      active
        ? [
            h("div", { style: { font: "700 14px var(--head)", letterSpacing: ".04em", wordBreak: "break-all" } }, active.file),
            h("div", { class: "mini" }, active.status_text || active.phase),
            meter("", "", active.progress, "solid"),
            row("%", active.progress_text || `${Math.round(active.progress * 100)}%`),
          ]
        : h("div", { class: "dim" }, t("web.now_idle", "Idle")),
    ),
    panel({ title: t("web.panel_downloads", "Downloads"), live: Boolean(dl.active) },
      dl.active
        ? [
            h("div", { class: "mini" }, dl.active),
            meter("", "", dl.fraction, dl.fraction > 0 ? "solid" : "indet"),
            row("Queue", String(dl.pending.length)),
            h("button", { class: "ghost", type: "button", onclick: () => act("cancel_download", dl.active) }, t("web.btn_cancel", "Cancel")),
          ]
        : h("div", { class: "dim" }, "—"),
    ),
  );
}

async function listenJob(j) {
  if (await act("mixer_open_job", j.id)) window.__bsrNav?.("mixer");
}

/** Context actions for one queue row (same set as the classic queue's right-click menu). */
export function jobMenuItems(j, s) {
  const running = s?.queue?.running;
  const items = [];
  if (j.status === "Pending") {
    items.push({ label: `⇡ ${t("queue.action_prioritize", "Move to Top")}`, onClick: () => act("prioritize_job", j.id) });
  }
  if (j.status === "Processing") {
    items.push({ label: `■ ${t("queue.stop", "Stop")}`, danger: true, disabled: !running, onClick: () => act("cancel_job", j.id) });
  }
  if (j.status === "Finished") {
    items.push({ label: `🎧 ${t("queue.action_listen", "Open in A/B Mixer")}`, onClick: () => listenJob(j) });
    items.push({ label: `🔬 ${t("queue.action_analyze", "Analyze in AI Audio Lab")}`, onClick: async () => { if (await act("lab_analyze_job", j.id)) window.__bsrNav?.("lab"); } });
    items.push({ label: `↗ ${t("queue.action_open_output", "Open Output Folder")}`, onClick: () => act("open_job_output", j.id) });
    if ((j.files || 0) >= 2) {
      items.push({
        label: `◎ ${t("web.action_stem_master", "Stem Master (stem-by-stem)")}`,
        disabled: Boolean(s?.lab?.master_running),
        onClick: async () => { if (await act("lab_stem_master_job", j.id, "streaming")) window.__bsrNav?.("lab"); },
      });
    }
  }
  if (items.length) items.push("-");
  items.push({ label: t("queue.action_open_file", "Open File"), onClick: () => act("open_job_input", j.id) });
  items.push({ label: t("queue.action_reveal_input", "Show in Folder"), onClick: () => act("reveal_job_input", j.id) });
  if (j.status !== "Processing") {
    items.push("-", { label: `✕ ${t("web.btn_remove", "Remove")}`, danger: true, onClick: () => act("remove_job", j.id) });
  }
  return items;
}

export function renderDock(root, s) {
  if (!s) return;
  const q = s.queue;
  const tools = h("span", { class: "tools" },
    h("button", { class: "ghost", type: "button", onclick: () => act("clear_finished") }, t("web.btn_clear_finished", "Clear finished")),
    h("button", { class: "ghost danger", type: "button", onclick: () => act("clear_all") }, t("web.btn_clear_all", "Clear all")),
    h("button", {
      class: "icon", type: "button", "aria-label": "Collapse",
      onclick: () => { document.getElementById("app").classList.toggle("dock-collapsed"); },
    }, "▾"),
  );
  const body = q.jobs.length
    ? h("table", { class: "q" },
        h("colgroup", {}, h("col", { style: { width: "40px" } }), h("col", {}), h("col", { style: { width: "25%" } }), h("col", { style: { width: "16%" } }), h("col", { style: { width: "19%" } }), h("col", { style: { width: "112px" } })),
        h("thead", {}, h("tr", {}, ["#", t("queue.col_file", "Track"), t("queue.col_model", "Model"), t("queue.col_progress", "Progress"), t("queue.col_status", "Status"), ""].map((x) => h("th", {}, x)))),
        h("tbody", {},
          q.jobs.map((j, i) => h("tr", {
            class: j.status === "Processing" ? "act" : "",
            oncontextmenu: (e) => {
              e.preventDefault();
              const tr = e.currentTarget;
              tr.classList.add("ctx");
              const menu = showMenu(e.clientX, e.clientY, jobMenuItems(j, s));
              if (!menu) tr.classList.remove("ctx");
              else new MutationObserver((_, obs) => { if (!menu.isConnected) { tr.classList.remove("ctx"); obs.disconnect(); } }).observe(document.body, { childList: true });
            },
            ondblclick: () => j.status === "Finished" && listenJob(j),
          },
            h("td", {}, String(i + 1).padStart(2, "0")),
            h("td", { title: j.input_file }, j.file),
            h("td", { title: j.model_id }, j.model_id === s.model?.id ? s.model.name : j.model_id),
            h("td", {}, h("div", { class: "bar thin solid" }, h("i", { style: { width: `${Math.round(j.progress * 100)}%` } }))),
            h("td", { class: statusClass(j), title: j.error || j.status_text }, j.status === "Failed" ? j.error || j.status_text : j.status_text || j.status),
            h("td", { class: "actions" },
              j.status === "Finished"
                ? h("button", { class: "icon", type: "button", title: t("queue.action_listen", "Open in A/B Mixer"), "aria-label": t("queue.action_listen", "Open in A/B Mixer"), onclick: () => listenJob(j) }, "🎧")
                : null,
              j.status !== "Processing"
                ? h("button", { class: "icon danger", type: "button", title: t("web.btn_remove", "Remove"), "aria-label": t("web.btn_remove", "Remove"), onclick: () => act("remove_job", j.id) }, "✕")
                : null,
              h("button", {
                class: "icon", type: "button", title: t("web.btn_more", "More actions"), "aria-label": t("web.btn_more", "More actions"), "aria-haspopup": "menu",
                onclick: (e) => showMenuAt(e.currentTarget, jobMenuItems(j, s)),
              }, "⋯"),
            ),
          )),
        ))
    : h("div", { class: "empty" }, t("web.queue_empty", "Queue is empty. Drop audio files or a folder."));

  const dock = panel({ title: t("web.panel_queue", "Auxiliary panel"), sub: t("web.panel_queue_sub", "process queue"), tools, live: q.running }, body);
  dock.classList.add("dock");
  dock.id = "dock";
  root.replaceWith(dock);
  return dock;
}

export function renderFoot(s) {
  document.getElementById("foot-left").textContent = `» ${store.page}`;
  document.getElementById("foot-mid").textContent = store.preview ? "Preview mode — mock backend" : (s?.hardware?.label || "");
  document.getElementById("foot-mid").className = store.preview ? "preview-badge" : "";
  document.getElementById("foot-right").textContent = (s?.language || "en").toUpperCase();
}
