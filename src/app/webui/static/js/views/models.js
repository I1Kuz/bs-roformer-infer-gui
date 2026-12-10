// MODELS page: filters | catalog table | detail card.

import { act } from "../actions.js";
import { h, mount, panel, row, toggle } from "../dom.js";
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

function detail(m, s) {
  if (!m) return panel({ title: t("web.nav_models", "Models"), sub: "detail" }, h("div", { class: "empty" }, "—"));
  const current = s?.model?.id === m.id;
  const dl = s?.downloads;
  const downloading = m.download || (dl && dl.active === m.id);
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
      m.author ? row("Author", m.author) : null,
      row("Status", m.installed ? t("web.status_installed", "Installed") : downloading ? t("web.status_downloading", "Downloading") : t("web.status_online", "Online"), m.installed ? "st-ok" : "st-warn"),
      m.notes ? h("div", { class: "notes" }, m.notes) : null,
      h("div", { class: "actions" },
        h("button", {
          class: "primary", type: "button", disabled: current,
          onclick: async () => { if (await act("select_model", m.id)) { await loadModels(); rerender(); } },
        }, current ? `✓ ${t("web.status_active", "Active")}` : t("web.btn_use_model", "Use model")),
        !m.installed
          ? downloading
            ? h("button", { type: "button", onclick: async () => { await act("cancel_download", m.id); await loadModels(); rerender(); } }, t("web.btn_cancel", "Cancel"))
            : h("button", { type: "button", onclick: async () => { await act("download_models", [m.id]); await loadModels(); rerender(); } }, t("web.btn_download", "Download"))
          : null,
        h("button", {
          class: "ghost", type: "button",
          onclick: async () => { await act("toggle_favorite", m.id); await loadModels(); rerender(); },
        }, m.favorite ? `☆ ${t("web.btn_unfavorite", "Unfavorite")}` : `★ ${t("web.btn_favorite", "Favorite")}`),
      ),
    ),
  );
}

export function renderModels(root, s) {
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
  const catalog = panel({ title: t("web.nav_models", "Models"), sub: "catalog" }, table);
  catalog.querySelector(".pb").style.padding = "0";

  mount(root, filters, catalog, detail(all.find((m) => m.id === ui.sel), s));
}
