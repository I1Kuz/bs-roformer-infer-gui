// MODELS page: filters | catalog table | detail card.

import { act } from "../actions.js";
import { closeModal, h, meter, mount, panel, row, select, showMenuAt, showModal, toast, toggle } from "../dom.js";
import { store, t } from "../store.js";

const ui = { query: "", installedOnly: false, favoritesOnly: false, arch: "", sel: null, sort: "name" };

export async function loadModels() {
  const data = await act("list_models");
  if (data) store.models = data;
  return data;
}

function filtered(models) {
  const q = ui.query.trim().toLowerCase();
  return models
    .filter((m) => !ui.installedOnly || m.installed)
    .filter((m) => !ui.favoritesOnly || m.favorite)
    .filter((m) => !ui.arch || m.architecture === ui.arch)
    .filter((m) => !q || `${m.name} ${m.id} ${m.category} ${m.stems.join(" ")} ${m.author}`.toLowerCase().includes(q))
    .sort((a, b) => {
      if (ui.sort === "size") return a.size_mb - b.size_mb;
      if (ui.sort === "arch") return a.architecture.localeCompare(b.architecture) || a.name.localeCompare(b.name);
      return Number(b.favorite) - Number(a.favorite) || Number(b.installed) - Number(a.installed) || a.name.localeCompare(b.name);
    });
}

function rerender() {
  renderModels(document.getElementById("page-models"), store.state);
}

// --- Integrity check (runs in Python; progress/result arrive as "verify" events) -----------------

function verifyBox(m) {
  const v = store.verify;
  if (!v || v.model_id !== m.id) return null;
  return h("div", { class: "verify-box", id: "verify-box", "aria-live": "polite" },
    h("div", { class: "mini" }, t("model_dialog.verify_title", "Integrity Check")),
    meter("", "", v.fraction, v.fraction > 0 ? "solid" : "indet"),
    h("div", { class: "dim", id: "verify-detail" }, v.detail || "…"),
  );
}

function showVerifyReport(name, result) {
  const actions = [h("button", { type: "button", class: result.can_redownload ? "ghost" : "primary", onclick: closeModal }, "OK")];
  if (result.can_redownload) {
    actions.push(h("button", {
      type: "button", class: "primary",
      onclick: async () => {
        closeModal();
        const res = await act("redownload_model", result.model_id);
        if (res?.catalog) { store.models = res.catalog; rerenderIfVisible(); }
      },
    }, t("web.btn_download", "Download")));
  }
  showModal({
    title: t("model_dialog.verify_title", "Integrity Check"),
    sub: name,
    body: [
      h("pre", { class: `report-pre ${result.ok ? "" : "st-warn"}` }, result.message || result.status),
      result.can_redownload ? h("p", {}, t("model_dialog.verify_redownload_prompt", "Delete the damaged files and download the model again?")) : null,
    ],
    actions,
  });
}

/** Handles Python "verify" events: started | progress | done. */
export function onVerifyEvent(ev) {
  if (ev.kind === "started" || ev.kind === "progress") {
    const first = !store.verify || store.verify.model_id !== ev.model_id;
    store.verify = { model_id: ev.model_id, fraction: ev.fraction || 0, detail: ev.detail || "" };
    const box = document.getElementById("verify-box");
    if (box && !first) {
      // Update in place: a full re-render ten times a second would steal focus from the search field.
      const bar = box.querySelector(".bar");
      bar.classList.toggle("indet", !(ev.fraction > 0));
      bar.classList.toggle("solid", ev.fraction > 0);
      bar.querySelector("i").style.width = `${(Math.max(0, Math.min(1, ev.fraction || 0)) * 100).toFixed(1)}%`;
      box.querySelector("#verify-detail").textContent = ev.detail || "…";
    } else {
      rerenderIfVisible();
    }
    return;
  }
  if (ev.kind !== "done") return;
  store.verify = null;
  if (ev.result?.catalog) store.models = ev.result.catalog;
  rerenderIfVisible();
  if (ev.cancelled) toast(ev.message || t("model_dialog.verify_cancelled", "Integrity check cancelled."));
  else if (ev.error) toast(ev.error, "error");
  else if (ev.result) showVerifyReport(ev.name || ev.model_id, ev.result);
}

function rerenderIfVisible() {
  if (store.page === "models") rerender();
}

function openEditLocalModal(m) {
  const nameIn = h("input", { type: "text", value: m.name, maxLength: 120, "aria-label": t("model_dialog.edit_name_label", "Display Name") });
  const descIn = h("textarea", { maxLength: 2000, "aria-label": t("model_dialog.edit_description_label", "Description") });
  descIn.value = m.description || "";
  const save = async () => {
    const name = nameIn.value.trim();
    if (!name) { toast(t("web.err_name_required", "Enter a model name."), "error"); nameIn.focus(); return; }
    const res = await act("update_local_model", m.id, name, descIn.value);
    if (res?.catalog) {
      store.models = res.catalog;
      closeModal();
      rerender();
    }
  };
  nameIn.addEventListener("keydown", (e) => { if (e.key === "Enter") void save(); });
  showModal({
    title: t("model_dialog.edit_local_title", "Edit Local Model"),
    sub: m.id,
    body: [
      h("div", { class: "row" }, h("span", {}, t("model_dialog.edit_name_label", "Display Name").replace(/:$/, "")), nameIn),
      h("div", { class: "mini" }, t("model_dialog.edit_description_label", "Description").replace(/:$/, "")),
      descIn,
    ],
    actions: [
      h("button", { type: "button", class: "ghost", onclick: closeModal }, t("web.modal_cancel", "Cancel")),
      h("button", { type: "button", class: "primary", onclick: save }, t("model_dialog.btn_save", "Save")),
    ],
  });
  nameIn.focus();
  nameIn.select();
}

async function useModel(m) {
  if (await act("select_model", m.id)) { await loadModels(); rerender(); }
}

async function startVerify(m) {
  const res = await act("verify_model", m.id);
  if (res && !store.verify) onVerifyEvent({ kind: "started", model_id: m.id, fraction: 0, detail: "" });
}

/** One primary action per card: download when missing, otherwise use (or show it is active). */
function primaryAction(m, current, downloading) {
  if (!m.installed) {
    return downloading
      ? h("button", { type: "button", onclick: async () => { await act("cancel_download", m.id); await loadModels(); rerender(); } }, t("web.btn_cancel", "Cancel"))
      : h("button", { class: "primary", type: "button", onclick: async () => { await act("download_models", [m.id]); await loadModels(); rerender(); } }, t("web.btn_download", "Download"));
  }
  return h("button", { class: "primary", type: "button", disabled: current, onclick: () => useModel(m) },
    current ? `✓ ${t("web.status_active", "Active")}` : t("web.btn_use_model", "Use model"));
}

/** Secondary and maintenance actions live in the "⋯" menu. */
function modelMenuItems(m, current) {
  const items = [];
  if (!m.installed && !current) items.push({ label: t("web.btn_use_model", "Use model"), onClick: () => useModel(m) });
  if (m.installed) {
    items.push({ label: t("web.btn_verify", "Verify"), disabled: Boolean(store.verify), onClick: () => startVerify(m) });
  }
  if (m.source === "local") {
    items.push({ label: t("model_dialog.btn_edit_local", "Edit Local...").replace(/\.\.\.$|…$/, ""), onClick: () => openEditLocalModal(m) });
  }
  const danger = [];
  if (m.can_delete) {
    danger.push({
      label: t("web.btn_delete_cache", "Delete cache"), danger: true,
      onClick: () => confirmActionModal(
        t("web.confirm_delete_title", "Confirm Deletion"),
        t("model_dialog.confirm_delete_body", "Delete cached files for {name} ({size})?", { name: m.name, size: `${m.managed_mb} MB` }),
        t("web.btn_delete_cache", "Delete cache"),
        true,
        async () => {
          const res = await act("delete_model_cache", m.id);
          if (res?.catalog) store.models = res.catalog;
          rerender();
        },
      ),
    });
  }
  if (m.source === "local") {
    danger.push({
      label: t("web.btn_remove_local", "Remove local"), danger: true,
      onClick: () => confirmActionModal(
        t("web.confirm_delete_title", "Confirm Deletion"),
        m.name,
        t("web.btn_remove_local", "Remove local"),
        true,
        async () => {
          const res = await act("remove_local_model", m.id);
          if (res?.catalog) store.models = res.catalog;
          rerender();
        },
      ),
    });
  }
  if (danger.length) {
    if (items.length) items.push("-");
    items.push(...danger);
  }
  if (!items.length) items.push({ label: "—", disabled: true, onClick: () => {} });
  return items;
}

function confirmActionModal(title, bodyText, confirmLabel, danger, onConfirm) {
  showModal({
    title,
    body: [h("div", { style: { whiteSpace: "pre-wrap", fontSize: "12px", lineHeight: "1.5" } }, bodyText)],
    actions: [
      h("button", { type: "button", class: "ghost", onclick: closeModal }, t("web.modal_cancel", "Cancel")),
      h("button", {
        type: "button", class: danger ? "stop" : "primary",
        onclick: async () => { closeModal(); await onConfirm(); },
      }, confirmLabel),
    ],
  });
}

function openImportLocalModal(data, s) {
  const archList = data.local_architectures || ["mel_band_roformer", "bs_roformer", "mdx23c", "scnet", "bandit_v2", "bandit", "vr"];
  let chosenArch = archList[0] || "mel_band_roformer";
  let policy = "copy";
  const nameIn = h("input", { type: "text", placeholder: "My Custom RoFormer" });
  const weightsIn = h("input", { type: "text", placeholder: "weights.ckpt / .safetensors" });
  const configIn = h("input", { type: "text", placeholder: "config.yaml" });
  const matchNote = h("div", { class: "dim", style: { fontSize: "11px", marginTop: "6px" } }, "");

  showModal({
    title: t("local_import.title", "Import Local Model"),
    sub: "checkpoint + config",
    body: [
      h("div", { class: "row" }, h("span", {}, t("local_import.model_name", "Model Name")), nameIn),
      h("div", { class: "row" }, h("span", {}, t("local_import.architecture", "Architecture")), select(chosenArch, archList, (v) => { chosenArch = v; })),
      h("div", { class: "mini" }, t("local_import.weights_file", "Weights File")),
      h("div", { class: "lab-file-row" },
        weightsIn,
        h("button", {
          type: "button", class: "sm",
          onclick: async () => {
            const res = await act("pick_weights_file");
            if (!res) return;
            weightsIn.value = res.weights_path || "";
            if (!nameIn.value.trim() && res.suggested_name) nameIn.value = res.suggested_name;
            if (!configIn.value.trim() && res.config_path) {
              configIn.value = res.config_path;
              matchNote.textContent = t("local_import.config_autofilled_fmt", "Auto-detected config: {name}", { name: res.config_path.split(/[\\/]/).pop() });
            }
          },
        }, t("local_import.browse", "Browse...")),
      ),
      h("div", { class: "mini" }, t("local_import.config_file", "YAML Config File")),
      h("div", { class: "lab-file-row" },
        configIn,
        h("button", {
          type: "button", class: "sm",
          onclick: async () => {
            const res = await act("pick_config_file");
            if (res?.config_path) configIn.value = res.config_path;
          },
        }, t("local_import.browse", "Browse...")),
      ),
      h("div", { class: "btnrow" },
        h("button", {
          type: "button", class: "sm ghost",
          disabled: Boolean(s?.settings?.offline_mode),
          onclick: async () => {
            const w = weightsIn.value.trim();
            if (!w) { matchNote.textContent = t("local_import.match_need_weights", "Select weights first."); return; }
            const res = await act("match_local_config", chosenArch, w);
            if (!res) return;
            if (res.matched) {
              configIn.value = res.config_path;
              matchNote.textContent = t("local_import.match_found_fmt", "Matched config from {name}", { name: res.source_model_name });
            } else {
              matchNote.textContent = t("local_import.match_none", "No matching catalog config found.");
            }
          },
        }, t("local_import.btn_match_config", "Auto-Match Catalog Config")),
      ),
      matchNote,
      h("div", { class: "row" },
        h("span", {}, t("local_import.storage_policy", "Storage")),
        select(policy, [
          { value: "copy", label: t("local_import.policy_copy", "Copy into library") },
          { value: "reference", label: t("local_import.policy_reference", "Reference in place") },
        ], (v) => { policy = v; }),
      ),
      h("div", { class: "dim", style: { fontSize: "10px", marginTop: "8px", lineHeight: "1.4" } }, t("local_import.security_note", "")),
    ],
    actions: [
      h("button", { type: "button", class: "ghost", onclick: closeModal }, t("local_import.btn_cancel", "Cancel")),
      h("button", {
        type: "button", class: "primary",
        onclick: async () => {
          const w = weightsIn.value.trim();
          if (!w) { toast(t("local_import.err_no_weights", "Select a weights file."), "error"); return; }
          const res = await act("import_local_model", nameIn.value.trim(), chosenArch, w, configIn.value.trim() || null, policy);
          if (res?.catalog) {
            store.models = res.catalog;
            ui.sel = res.model_id || ui.sel;
            closeModal();
            rerender();
          }
        },
      }, t("local_import.btn_import", "Import Model")),
    ],
  });
}

function detail(m, s) {
  if (!m) return panel({ title: t("web.nav_models", "Models"), sub: "detail" }, h("div", { class: "empty" }, "—"));
  const current = s?.model?.id === m.id;
  const dl = s?.downloads;
  const downloading = m.download || (dl && dl.active === m.id);
  const storageText = m.managed_mb ? `${m.storage_location || "managed"} (${m.managed_mb} MB)` : (m.storage_location && m.storage_location !== "none" ? m.storage_location : "—");
  return panel(
    { title: t("web.nav_models", "Models"), sub: m.architecture, live: current },
    h("div", { class: "detail" },
      h("h2", {}, m.favorite ? h("span", { class: "star" }, "★ ") : null, m.name),
      h("div", {}, m.recommended.map((x) => h("span", { class: "tag" }, x.replace(/_/g, " ")))),
      row("ID", m.id),
      row("Arch", m.architecture),
      row(t("web.stems_label", "Stems"), m.stems.join(", ")),
      row("Size", m.size_mb ? `${m.size_mb} MB` : "—"),
      row(t("web.vram_label", "VRAM"), m.vram_gb ? `~${m.vram_gb} GB` : "—"),
      row(t("web.storage_label", "Storage"), storageText),
      m.author ? row("Author", m.author) : null,
      row("Status", m.installed ? t("web.status_installed", "Installed") : downloading ? t("web.status_downloading", "Downloading") : t("web.status_online", "Online"), m.installed ? "st-ok" : "st-warn"),
      m.description && m.description !== m.notes ? h("div", { class: "notes" }, m.description) : null,
      m.notes ? h("div", { class: "notes" }, m.notes) : null,
      verifyBox(m),
      h("div", { class: "actions" },
        primaryAction(m, current, downloading),
        store.verify?.model_id === m.id
          ? h("button", { type: "button", onclick: () => act("cancel_verify") }, t("model_dialog.btn_cancel_verify", "Cancel Verify"))
          : null,
        h("div", { class: "btnrow", style: { marginTop: "0" } },
          h("button", {
            class: "ghost", type: "button", style: { flex: "1" },
            onclick: async () => { await act("toggle_favorite", m.id); await loadModels(); rerender(); },
          }, m.favorite ? `☆ ${t("web.btn_unfavorite", "Unfavorite")}` : `★ ${t("web.btn_favorite", "Favorite")}`),
          h("button", {
            type: "button", class: "icon", title: t("web.btn_more", "More actions"), "aria-label": t("web.btn_more", "More actions"), "aria-haspopup": "menu",
            onclick: (e) => showMenuAt(e.currentTarget, modelMenuItems(m, current)),
          }, "⋯"),
        ),
      ),
    ),
  );
}

// ---------------------------------------------------------------- Add-ons

export async function loadAddons() {
  const res = await act("addons_list");
  if (res) store.addons = res;
  return res;
}

export function onAddonEvent(p) {
  if (!store.addons) return;
  if (p.kind === "progress") {
    store.addons.log = [...(store.addons.log || []), p.line].slice(-12);
    const box = document.querySelector("#page-models .addon-log");
    if (box) { box.textContent = store.addons.log.join("\n"); box.scrollTop = box.scrollHeight; }
    return;
  }
  if (p.kind === "done") {
    if (p.ok) toast(t("web.addon_installed", "Add-on installed: {id}", { id: p.addon_id }));
    else if (p.error) toast(p.error, "error");
  }
  void loadAddons().then(() => store.page === "models" && rerender());
}

function addonCard(a, data) {
  const stateText = {
    not_installed: t("web.addon_not_installed", "Not installed"),
    installing: t("web.addon_installing", "Installing…"),
    ready: t("web.addon_ready", "Ready"),
    error: t("web.addon_error", "Error"),
  }[a.state] || a.state;
  const stateCls = a.state === "ready" ? "st-ok" : a.state === "installing" ? "st-run" : a.state === "error" ? "st-err" : "dim";
  const busy = Boolean(data.installing);
  let action;
  if (a.state === "installing") {
    action = h("button", { type: "button", class: "danger", onclick: () => act("addons_cancel") }, t("web.btn_cancel", "Cancel"));
  } else if (a.state === "ready") {
    action = h("button", {
      type: "button", class: "danger",
      onclick: () => confirmActionModal(
        t("web.confirm_delete_title", "Confirm Deletion"),
        t("web.addon_uninstall_body", "Remove {name} and its environment ({path})?", { name: a.name, path: a.path }),
        t("web.btn_uninstall", "Uninstall"),
        true,
        async () => { const r = await act("addons_uninstall", a.id); if (r) { store.addons = r; rerender(); } },
      ),
    }, t("web.btn_uninstall", "Uninstall"));
  } else {
    action = h("button", {
      type: "button", class: "primary", disabled: busy,
      onclick: () => confirmActionModal(
        t("web.addon_install_title", "Install add-on"),
        t("web.addon_install_body", "Download and install {name} (~{size} MB, license {license}) into an isolated environment? Packages: {packages}", {
          name: a.name, size: a.size_mb, license: a.license, packages: a.packages.join(", "),
        }),
        t("web.btn_install", "Install"),
        false,
        async () => { const r = await act("addons_install", a.id); if (r) { store.addons = r; rerender(); } },
      ),
    }, t("web.btn_install", "Install"));
  }
  return h("div", { class: "addon-card" },
    h("header", {}, h("b", {}, a.name), h("span", { class: stateCls }, stateText), action),
    h("p", {}, a.description),
    h("div", { class: "addon-meta" },
      h("span", { class: a.copyleft ? "tag warn" : "tag" }, a.license),
      h("span", { class: "tag" }, `~${a.size_mb} MB`),
      h("span", { class: "tag" }, `Python ${a.python}`),
      ...a.operations.map((op) => h("span", { class: "tag" }, op)),
      a.needs_ffmpeg ? h("span", { class: data.ffmpeg ? "tag" : "tag warn" }, data.ffmpeg ? "FFmpeg ✓" : t("web.addon_needs_ffmpeg", "Needs FFmpeg in PATH")) : null,
    ),
    a.copyleft ? h("p", {}, t("web.addon_gpl_note", "GPL-3.0: installed separately and run out-of-process; it is not bundled with the app.")) : null,
    a.notes ? h("p", {}, a.notes) : null,
    a.error ? h("div", { class: "st-err" }, a.error) : null,
  );
}

function addonsPanel() {
  const data = store.addons;
  if (!data) {
    void loadAddons().then(() => store.page === "models" && rerender());
    return panel({ title: t("web.addons_title", "Add-ons") }, h("div", { class: "empty" }, "…"));
  }
  return panel({ title: t("web.addons_title", "Add-ons"), sub: t("web.addons_sub", "optional mastering engines") },
    !data.uv ? h("div", { class: "dim", style: { fontSize: "11px", marginBottom: "6px" } }, t("web.addons_no_uv", "uv not found: falls back to python -m venv + pip (slower).")) : null,
    data.addons.map((a) => addonCard(a, data)),
    (data.log || []).length || data.installing ? h("pre", { class: "addon-log" }, (data.log || []).join("\n")) : null,
  );
}

function tabSwitch() {
  const tab = store.modelsTab || "models";
  const btn = (id, label) => h("button", {
    type: "button", class: "sm", role: "tab", "aria-selected": String(tab === id),
    onclick: () => { store.modelsTab = id; rerender(); },
  }, label);
  return h("div", { class: "subtabs", role: "tablist" }, btn("models", t("web.nav_models", "Models")), btn("addons", t("web.addons_title", "Add-ons")));
}

export function renderModels(root, s) {
  if (store.modelsTab === "addons") {
    const left = panel({ title: "Filter" }, tabSwitch(),
      h("div", { class: "dim", style: { fontSize: "11px" } }, t("web.addons_hint", "Add-ons unlock extra LAB steps: Matchering, VST3 plugins and AudioSR. Each lives in its own environment and can be removed at any time.")));
    const addonsEl = addonsPanel();
    addonsEl.style.gridColumn = "2 / 4";
    mount(root, left, addonsEl);
    return;
  }
  const data = store.models;
  if (!data) {
    mount(root, panel({ title: t("web.nav_models", "Models") }, h("div", { class: "empty" }, "…")));
    void loadModels().then(() => store.page === "models" && rerender());
    return;
  }
  const all = data.models;
  const list = filtered(all);
  if (!ui.sel || !all.some((m) => m.id === ui.sel)) ui.sel = data.selected || all[0]?.id || null;
  const archs = [...new Set(all.map((m) => m.architecture))].sort();

  const search = h("input", { type: "search", placeholder: t("web.models_search", "Search models"), value: ui.query, "aria-label": t("web.models_search", "Search models") });
  search.addEventListener("input", () => {
    ui.query = search.value;
    const pos = search.selectionStart;
    rerender();
    const again = document.querySelector("#page-models input[type=search]");
    again?.focus();
    again?.setSelectionRange(pos, pos);
  });

  const filters = panel({ title: "Filter", sub: t("web.models_count_fmt", "{shown} of {total} models", { shown: list.length, total: all.length }) },
    tabSwitch(),
    h("div", { class: "filters" },
      search,
      h("select", { onchange: (e) => { ui.arch = e.target.value; rerender(); } },
        h("option", { value: "" }, t("web.models_all_arch", "All architectures")),
        archs.map((a) => h("option", { value: a, selected: a === ui.arch }, a))),
      toggle(ui.installedOnly, (v) => { ui.installedOnly = v; rerender(); }, t("web.models_installed_only", "Installed only")),
      toggle(ui.favoritesOnly, (v) => { ui.favoritesOnly = v; rerender(); }, t("web.models_favorites", "Favorites")),
    ),
  );

  const head = (label, key) => h("th", { onclick: () => { ui.sort = key; rerender(); } }, label, ui.sort === key ? " ▾" : "");
  const table = h("table", { class: "models" },
    h("colgroup", {}, h("col", {}), h("col", { style: { width: "22%" } }), h("col", { style: { width: "14%" } }), h("col", { style: { width: "11%" } }), h("col", { style: { width: "19%" } })),
    h("thead", {}, h("tr", {}, head("Name", "name"), head("Arch", "arch"), h("th", {}, t("web.stems_label", "Stems")), head("Size", "size"), h("th", {}, "Status"))),
    h("tbody", {},
      list.map((m) => h("tr", {
        class: `${m.id === ui.sel ? "sel" : ""} ${m.id === data.selected ? "cur" : ""}`,
        onclick: () => { ui.sel = m.id; rerender(); },
        ondblclick: async () => { if (await act("select_model", m.id)) { await loadModels(); rerender(); } },
      },
        h("td", { title: m.id }, m.favorite ? h("span", { class: "star" }, "★ ") : null, m.name),
        h("td", {}, m.architecture),
        h("td", { title: m.stems.join(", ") }, String(m.stems.length)),
        h("td", {}, m.size_mb ? `${m.size_mb} MB` : "—"),
        h("td", { class: m.installed ? "st-ok" : m.download ? "st-run" : "dim" },
          m.installed ? t("web.status_installed", "Installed") : m.download ? t("web.status_downloading", "Downloading") : t("web.status_online", "Online")),
      )),
    ),
  );
  const catalogTools = [
    h("button", { type: "button", class: "sm ghost", onclick: () => openImportLocalModal(data, s) }, `+ ${t("web.btn_import_local", "Import local")}`),
    h("button", {
      type: "button", class: "sm ghost",
      onclick: async () => {
        const res = await act("cleanup_storage", "all");
        if (res?.catalog) {
          store.models = res.catalog;
          toast(`${t("web.btn_clean_storage", "Clean temp")}: ${res.freed_mb ?? 0} MB`);
          rerender();
        }
      },
    }, t("web.btn_clean_storage", "Clean temp")),
  ];
  const sub = data.cache_mb != null ? t("web.cache_total_fmt", "Cache: {mb} MB", { mb: data.cache_mb }) : "catalog";
  const catalog = panel({ title: t("web.nav_models", "Models"), sub, tools: catalogTools }, table);
  catalog.querySelector(".pb").style.padding = "0";

  mount(root, filters, catalog, detail(all.find((m) => m.id === ui.sel), s));
}
