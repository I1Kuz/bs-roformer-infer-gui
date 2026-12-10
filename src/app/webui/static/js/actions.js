// Calls the backend, applies returned state, reports errors as toasts.

import { call } from "./api.js";
import { toast } from "./dom.js";
import { setState, store, notify } from "./store.js";

function looksLikeState(data) {
  return data && typeof data === "object" && "settings" in data && "queue" in data;
}

function looksLikeQueue(data) {
  return data && typeof data === "object" && Array.isArray(data.jobs) && "counts" in data;
}

function looksLikeMixer(data) {
  return data && typeof data === "object" && "has_session" in data && Array.isArray(data.waveform_peaks);
}

function looksLikeLab(data) {
  return data && typeof data === "object" && "analyzing" in data && "chain_running" in data;
}

function looksLikeBench(data) {
  return data && typeof data === "object" && Array.isArray(data.available_models) && Array.isArray(data.outcomes) && Array.isArray(data.history);
}

export async function act(method, ...args) {
  try {
    const data = await call(method, ...args);
    if (looksLikeState(data)) setState(data);
    else if (looksLikeQueue(data) && store.state) {
      store.state.queue = data;
      notify("queue");
    } else if (looksLikeMixer(data) && store.state) {
      store.state.mixer = data;
      notify("mixer");
    } else if (looksLikeLab(data) && store.state) {
      store.state.lab = data;
      notify("lab");
    } else if (looksLikeBench(data) && store.state) {
      store.state.bench = data;
      notify("bench");
    }
    return data;
  } catch (err) {
    toast(err.message || String(err), "error");
    return undefined;
  }
}

export async function refreshState() {
  return act("get_state");
}
