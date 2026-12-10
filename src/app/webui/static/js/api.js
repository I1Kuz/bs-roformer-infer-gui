// Bridge to Python (window.pywebview.api). Without pywebview (plain browser) a mock backend is used so the
// UI can be previewed and styled; the footer then shows PREVIEW MODE.

import { createMock } from "./mock.js";

let backend = null;

function waitForPywebview(timeoutMs) {
  return new Promise((resolve) => {
    if (typeof window.pywebview?.api?.get_state === "function") return resolve(true);
    const started = Date.now();
    window.addEventListener("pywebviewready", () => {
      if (typeof window.pywebview?.api?.get_state === "function") resolve(true);
    }, { once: true });
    const timer = setInterval(() => {
      if (typeof window.pywebview?.api?.get_state === "function") {
        clearInterval(timer);
        resolve(true);
      } else if (Date.now() - started > timeoutMs) {
        clearInterval(timer);
        resolve(false);
      }
    }, 50);
  });
}

export async function connect() {
  const real = await waitForPywebview(1500);
  backend = real ? window.pywebview.api : createMock((batch) => window.__bsrEvents?.(batch));
  return !real;
}

export class ApiError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

/** Calls a backend method and unwraps {ok, data | error}. */
export async function call(method, ...args) {
  if (!backend) throw new ApiError("NOT_CONNECTED", "Backend is not connected");
  const fn = backend[method];
  if (typeof fn !== "function") throw new ApiError("NO_METHOD", `Unknown API method: ${method}`);
  const res = await fn(...args);
  if (res && res.ok) return res.data;
  const err = res?.error || { code: "UNKNOWN", message: "Unknown error" };
  throw new ApiError(err.code, err.message);
}
