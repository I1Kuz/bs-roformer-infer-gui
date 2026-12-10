// Global app state + translations with change notification.

const listeners = new Set();

export const store = {
  state: null,
  tr: {},
  models: null,
  chainsData: null,
  verify: null,
  page: "separate",
  preview: false,
};

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function notify(what = "all") {
  for (const fn of listeners) {
    try {
      fn(what);
    } catch (err) {
      console.error(err);
    }
  }
}

export function setState(next, what = "all") {
  if (next) store.state = next;
  notify(what);
}

/** t("web.nav_models", "Models") — translation lookup with an English fallback. */
export function t(path, fallback = "", vars = null) {
  let cur = store.tr;
  for (const part of path.split(".")) {
    cur = cur && typeof cur === "object" ? cur[part] : undefined;
  }
  let text = typeof cur === "string" && cur ? cur : fallback;
  if (vars) {
    for (const [k, v] of Object.entries(vars)) text = text.replaceAll(`{${k}}`, String(v));
  }
  return text;
}

export function updateJob(job) {
  const q = store.state?.queue;
  if (!q) return;
  const idx = q.jobs.findIndex((j) => j.id === job.id);
  if (idx >= 0) q.jobs[idx] = job;
  else q.jobs.push(job);
}
