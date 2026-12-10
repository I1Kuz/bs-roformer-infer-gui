// Tiny DOM helpers. Text is always set through textContent (never innerHTML) so file names stay inert.

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "style") Object.assign(el.style, value);
    else if (key === "dataset") Object.assign(el.dataset, value);
    else if (key.startsWith("on") && typeof value === "function") el.addEventListener(key.slice(2), value);
    else if (key in el && key !== "list") el[key] = value;
    else el.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat(Infinity)) {
    if (child === undefined || child === null || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

export function mount(target, ...children) {
  target.replaceChildren(...children.flat(Infinity).filter(Boolean));
}

export function panel({ title, sub, tools, live = false, cls = "", boot = false }, ...body) {
  return h(
    "section",
    { class: `panel ${cls} ${boot ? "boot" : ""}` },
    h("div", { class: `ph ${live ? "live" : ""}` },
      h("i", { class: "puck", "aria-hidden": "true" }),
      h("h3", {}, title, h("sup", {}, "™")),
      sub ? h("span", { class: "sub" }, sub) : null,
      h("span", { class: "tools" }, tools || h("span", { class: "ticks", "aria-hidden": "true" }, "▪▪▪")),
    ),
    h("div", { class: "pb" }, ...body),
  );
}

export function row(label, value, cls = "") {
  return h("div", { class: "row" }, h("span", {}, label), h("span", { class: `val ${cls}` }, value));
}

export function meter(label, valueText, fraction, cls = "") {
  const pct = Math.max(0, Math.min(1, fraction || 0)) * 100;
  return h("div", { class: "meter" },
    label ? h("label", {}, h("span", {}, label), h("span", {}, valueText || "")) : null,
    h("div", { class: `bar ${cls}` }, h("i", { style: { width: `${pct.toFixed(1)}%` } })),
  );
}

export function toggle(checked, onChange, label) {
  return h("label", { class: "toggle" },
    h("input", { type: "checkbox", checked, onchange: (e) => onChange(e.target.checked) }),
    h("span", { class: "sw", "aria-hidden": "true" }),
    label ? h("span", {}, label) : null,
  );
}

export function select(value, options, onChange, attrs = {}) {
  return h("select", { ...attrs, onchange: (e) => onChange(e.target.value) },
    options.map((o) => {
      const v = typeof o === "object" ? o.value : o;
      const l = typeof o === "object" ? o.label : o;
      return h("option", { value: v, selected: v === value }, l);
    }),
  );
}

export function toast(message, kind = "info") {
  const box = document.getElementById("toasts");
  const el = h("div", { class: `toast ${kind === "error" ? "err" : ""}` }, message);
  box.append(el);
  setTimeout(() => el.remove(), kind === "error" ? 7000 : 3500);
}

export function fmtDuration(sec) {
  if (!Number.isFinite(sec) || sec <= 0) return "—";
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

export function fmtTimecode(sec) {
  const safe = Number.isFinite(sec) && sec > 0 ? sec : 0;
  const m = Math.floor(safe / 60);
  const rem = safe - m * 60;
  return `${String(m).padStart(2, "0")}:${rem < 10 ? "0" : ""}${rem.toFixed(1)}`;
}

export function closeModal() {
  const root = document.getElementById("modal-root");
  if (root) root.replaceChildren();
}

export function hasOpenModal() {
  const root = document.getElementById("modal-root");
  return Boolean(root && root.childElementCount > 0);
}

export function showModal({ title, sub = "", body = [], actions = [] }) {
  const root = document.getElementById("modal-root");
  if (!root) return null;
  const backdrop = h("div", {
    class: "modal-backdrop",
    role: "dialog",
    "aria-modal": "true",
    onclick: (e) => { if (e.target === backdrop) closeModal(); },
  },
    panel({
      title,
      sub,
      cls: "modal-card",
      tools: h("button", { class: "icon", type: "button", "aria-label": "Close", onclick: closeModal }, "✕"),
    },
      ...body,
      actions.length ? h("div", { class: "btnrow", style: { justifyContent: "flex-end", marginTop: "14px" } }, ...actions) : null,
    ),
  );
  root.replaceChildren(backdrop);
  return backdrop;
}
