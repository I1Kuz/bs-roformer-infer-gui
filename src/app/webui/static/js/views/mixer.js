// MIXER page: TRANSPORT -> CHANNEL STRIPS -> MASTER & EXPORT with surgical telemetry updates.

import { act } from "../actions.js";
import { fmtTimecode, h, mount, panel, select, toast, toggle } from "../dom.js";
import { t } from "../store.js";
import { suggestWhenAnalyzed } from "./lab.js";

const ui = { exportFmt: null, draggingMaster: false, draggingTrack: null };
let refs = null;

function sessionSignature(m) {
  if (!m) return "none";
  return [
    Boolean(m.loading),
    Boolean(m.has_session),
    Boolean(m.has_original),
    m.title || "",
    m.model_name || "",
    (m.tracks || []).map((tr) => tr.track_id).join(","),
    (m.waveform_peaks || []).length,
  ].join("|");
}

function mixerState(s) {
  return s?.mixer || { has_session: false, loading: false, tracks: [], waveform_peaks: [], duration_sec: 0, position_sec: 0, master_gain: 1, level_match: true, ab_mode: "mix" };
}

export async function toggleMixerPlay(s) {
  const m = mixerState(s);
  if (!m.has_session) return;
  await act(m.playing ? "mixer_pause" : "mixer_play");
}

function seekFromEvent(e, waveBox, duration) {
  if (!duration || duration <= 0) return;
  const rect = waveBox.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
  void act("mixer_seek", frac * duration);
}

function makeMeterBar(initialPct = 0) {
  const fill = h("i", { style: { width: `${Math.max(0, Math.min(100, initialPct)).toFixed(1)}%` } });
  const bar = h("div", { class: "bar thin solid fast" }, fill);
  return { bar, fill };
}

export function updateMixerTelemetry(m) {
  if (!refs || !m) return;
  const playLabel = m.playing ? `⏸ ${t("preview.btn_pause", "Pause")}` : `▶ ${t("preview.btn_play", "Play")}`;
  if (refs.playBtn) {
    refs.playBtn.textContent = playLabel;
    refs.playBtn.classList.toggle("primary", !m.playing);
  }
  if (refs.transportPh) refs.transportPh.classList.toggle("live", Boolean(m.playing));
  if (refs.timeEl) refs.timeEl.textContent = `${fmtTimecode(m.position_sec)} / ${fmtTimecode(m.duration_sec)}`;

  if (refs.playheadEl && m.duration_sec > 0) {
    const pct = Math.max(0, Math.min(100, (m.position_sec / m.duration_sec) * 100));
    refs.playheadEl.style.left = `${pct.toFixed(2)}%`;
  }
  if (refs.loopRegionEl) {
    if (m.loop_enabled && m.duration_sec > 0) {
      const s = Math.max(0, m.loop_start_sec ?? 0);
      const e = Math.min(m.duration_sec, m.loop_end_sec ?? m.duration_sec);
      const leftPct = (s / m.duration_sec) * 100;
      const widthPct = Math.max(0.5, ((e - s) / m.duration_sec) * 100);
      refs.loopRegionEl.style.display = "block";
      refs.loopRegionEl.style.left = `${leftPct.toFixed(2)}%`;
      refs.loopRegionEl.style.width = `${widthPct.toFixed(2)}%`;
    } else {
      refs.loopRegionEl.style.display = "none";
    }
  }
  if (refs.abMixBtn && refs.abOrigBtn) {
    refs.abMixBtn.classList.toggle("on", m.ab_mode !== "original");
    refs.abOrigBtn.classList.toggle("on", m.ab_mode === "original");
  }
  if (refs.loopToggleInput) refs.loopToggleInput.checked = Boolean(m.loop_enabled);
  if (refs.levelToggleInput) refs.levelToggleInput.checked = Boolean(m.level_match);
  if (refs.masterBarL) refs.masterBarL.style.width = `${Math.max(0, Math.min(100, (m.master_peak_l || 0) * 100)).toFixed(1)}%`;
  if (refs.masterBarR) refs.masterBarR.style.width = `${Math.max(0, Math.min(100, (m.master_peak_r || 0) * 100)).toFixed(1)}%`;
  if (refs.clipPill) refs.clipPill.classList.toggle("on", Boolean(m.clipped));
  if (refs.masterRange && !ui.draggingMaster) {
    const mp = Math.round((m.master_gain ?? 1) * 100);
    refs.masterRange.value = String(mp);
    refs.masterRange.style.setProperty("--fill", `${mp}%`);
    if (refs.masterPct) refs.masterPct.textContent = `${mp}%`;
  }
  if (refs.exportBtn) refs.exportBtn.disabled = Boolean(m.exporting || !m.has_session);

  for (const tr of m.tracks || []) {
    const sr = refs.strips.get(tr.track_id);
    if (!sr) continue;
    sr.peakFill.style.width = `${Math.max(0, Math.min(100, (tr.peak || 0) * 100)).toFixed(1)}%`;
    sr.btnSolo.classList.toggle("on", Boolean(tr.solo));
    sr.btnMute.classList.toggle("on", Boolean(tr.mute));
    if (ui.draggingTrack !== tr.track_id) {
      const pct = Math.round((tr.gain ?? 1) * 100);
      sr.range.value = String(pct);
      sr.range.style.setProperty("--fill", `${(pct / 150) * 100}%`);
      sr.pctEl.textContent = `${pct}%`;
    }
  }
}

export function renderMixer(root, s) {
  if (!s) return;
  const m = mixerState(s);
  const sig = sessionSignature(m);
  if (refs && refs.root === root && refs.sig === sig && refs.lang === s.language) {
    updateMixerTelemetry(m);
    return;
  }

  const codecs = s.choices?.export_format || ["WAV 24-bit", "FLAC", "MP3 320kbps"];
  if (!ui.exportFmt || !codecs.includes(ui.exportFmt)) ui.exportFmt = codecs.includes("WAV 24-bit") ? "WAV 24-bit" : codecs[0];

  const openManifestBtn = h("button", { type: "button", class: "ghost", onclick: () => act("mixer_open_manifest") }, t("preview.btn_open_folder", "Open Result..."));

  if (!m.has_session) {
    refs = { root, sig, lang: s.language, strips: new Map() };
    const statusText = m.loading
      ? `${m.title || ""} — ${t("preview.loading_tracks", "Decoding & aligning tracks...")}`
      : m.load_error || t("preview.no_session", "Select a finished track in the queue (🎧) or open a result manifest folder.");
    mount(root,
      panel({
        title: t("web.panel_transport", "Transport"),
        sub: t("web.panel_transport_sub", "waveform & A/B deck"),
        cls: "mix-transport",
        live: Boolean(m.loading),
        tools: openManifestBtn,
      },
        h("div", { class: "empty" }, statusText),
      ),
    );
    return;
  }

  const srKhz = `${(m.sample_rate / 1000).toFixed(1).replace(/\.0$/, "")} kHz`;
  const attenTag = Math.abs((m.attenuation_factor || 1) - 1) > 1e-4
    ? h("span", { class: "tag" }, t("preview.atten_fmt", "Atten ×{factor}", { factor: Number(m.attenuation_factor).toFixed(2) }))
    : null;

  const waveBars = h("div", { class: "wave-bars" },
    (m.waveform_peaks || []).map((p) => h("i", { style: { height: `${Math.max(6, Math.round(p * 100))}%` } })),
  );
  const loopRegionEl = h("div", { class: "wave-loop" });
  const playheadEl = h("div", { class: "wave-head" });
  const waveBox = h("div", { class: "wave-box", title: t("web.mix_hint_ab", "Click waveform to seek") }, loopRegionEl, waveBars, playheadEl);

  let scrubbing = false;
  waveBox.addEventListener("pointerdown", (e) => {
    scrubbing = true;
    waveBox.setPointerCapture?.(e.pointerId);
    seekFromEvent(e, waveBox, m.duration_sec);
  });
  waveBox.addEventListener("pointermove", (e) => { if (scrubbing) seekFromEvent(e, waveBox, m.duration_sec); });
  waveBox.addEventListener("pointerup", () => { scrubbing = false; });

  const playBtn = h("button", { type: "button", class: m.playing ? "" : "primary", onclick: () => void toggleMixerPlay(s) },
    m.playing ? `⏸ ${t("preview.btn_pause", "Pause")}` : `▶ ${t("preview.btn_play", "Play")}`);
  const stopBtn = h("button", { type: "button", onclick: () => act("mixer_stop") }, `⏹ ${t("preview.btn_stop", "Stop")}`);
  const timeEl = h("span", { class: "mix-time" }, `${fmtTimecode(m.position_sec)} / ${fmtTimecode(m.duration_sec)}`);

  const abMixBtn = h("button", {
    type: "button", class: m.ab_mode !== "original" ? "on" : "", disabled: !m.has_original,
    onclick: () => act("mixer_set_ab", "mix"),
  }, t("preview.ab_mix", "Mix"));
  const abOrigBtn = h("button", {
    type: "button", class: m.ab_mode === "original" ? "on" : "", disabled: !m.has_original,
    onclick: () => act("mixer_set_ab", "original"),
  }, t("preview.ab_original", "Original"));
  const abGroup = h("div", { class: "seg", style: { minWidth: "155px" } }, abMixBtn, abOrigBtn);

  const loopToggle = toggle(Boolean(m.loop_enabled), (en) => {
    void act("mixer_set_loop", en, m.loop_start_sec ?? 0, m.loop_end_sec ?? m.duration_sec);
  }, t("preview.loop_ab", "Loop"));
  const loopToggleInput = loopToggle.querySelector("input");

  const btnSetA = h("button", {
    type: "button", class: "ghost",
    onclick: () => {
      const pos = mixerState(store.state).position_sec || 0;
      const dur = mixerState(store.state).duration_sec || 0;
      const curE = mixerState(store.state).loop_end_sec;
      const end = curE != null && curE > pos + 0.1 ? curE : dur;
      void act("mixer_set_loop", true, pos, end);
    },
  }, t("preview.loop_set_a", "Set A"));
  const btnSetB = h("button", {
    type: "button", class: "ghost",
    onclick: () => {
      const curM = mixerState(store.state);
      const start = curM.loop_start_sec ?? 0;
      const end = Math.max(curM.position_sec || 0, start + 0.1);
      void act("mixer_set_loop", true, start, end);
    },
  }, t("preview.loop_set_b", "Set B"));
  const btnClrLoop = h("button", {
    type: "button", class: "ghost",
    onclick: () => act("mixer_set_loop", false, null, null),
  }, t("preview.loop_clear", "Clear"));

  const levelToggle = toggle(Boolean(m.level_match), (en) => act("mixer_set_level_match", en), t("preview.level_match", "Level Match"));
  const levelToggleInput = levelToggle.querySelector("input");

  const transportPanel = panel({
    title: t("web.panel_transport", "Transport"),
    sub: t("web.panel_transport_sub", "waveform & A/B deck"),
    cls: "mix-transport",
    live: Boolean(m.playing),
    tools: openManifestBtn,
  },
    h("div", { class: "mix-meta" },
      h("span", { class: "mix-title" }, m.title || "—"),
      h("span", { class: "mix-sub" }, `${m.model_name || ""} · ${srKhz}`),
      attenTag,
    ),
    waveBox,
    h("div", { class: "mix-bar" },
      playBtn, stopBtn, timeEl, abGroup, loopToggle, btnSetA, btnSetB, btnClrLoop, levelToggle,
    ),
  );

  // Channel Strips
  const stripMap = new Map();
  const stripCards = (m.tracks || []).map((tr) => {
    const pct = Math.round((tr.gain ?? 1) * 100);
    const pctEl = h("span", { class: "strip-pct" }, `${pct}%`);
    const btnSolo = h("button", {
      type: "button", class: `sm solo ${tr.solo ? "on" : ""}`,
      onclick: () => act("mixer_set_track", tr.track_id, null, null, !mixerState(store.state).tracks.find((x) => x.track_id === tr.track_id)?.solo),
    }, t("preview.solo_short", "S"));
    const btnMute = h("button", {
      type: "button", class: `sm mute ${tr.mute ? "on" : ""}`,
      onclick: () => act("mixer_set_track", tr.track_id, null, !mixerState(store.state).tracks.find((x) => x.track_id === tr.track_id)?.mute, null),
    }, t("preview.mute_short", "M"));
    const range = h("input", {
      type: "range", min: 0, max: 150, step: 1, value: pct,
      "aria-label": `${tr.label} gain`,
      style: { "--fill": `${(pct / 150) * 100}%` },
    });
    range.addEventListener("pointerdown", () => { ui.draggingTrack = tr.track_id; });
    range.addEventListener("input", () => {
      const v = Number(range.value);
      pctEl.textContent = `${v}%`;
      range.style.setProperty("--fill", `${(v / 150) * 100}%`);
      void act("mixer_set_track", tr.track_id, v / 100, null, null);
    });
    range.addEventListener("change", () => { ui.draggingTrack = null; });
    range.addEventListener("dblclick", () => {
      range.value = "100";
      pctEl.textContent = "100%";
      range.style.setProperty("--fill", `${(100 / 150) * 100}%`);
      void act("mixer_set_track", tr.track_id, 1.0, null, null);
    });
    const peak = makeMeterBar((tr.peak || 0) * 100);
    stripMap.set(tr.track_id, { range, pctEl, btnSolo, btnMute, peakFill: peak.fill });
    return h("div", { class: "strip" },
      h("div", { class: "strip-head" }, h("b", { title: tr.label }, tr.label), pctEl),
      h("div", { class: "strip-ctl" }, btnSolo, btnMute, range),
      peak.bar,
    );
  });

  const channelsPanel = panel({
    title: t("web.panel_channels", "Stems"),
    sub: `${(m.tracks || []).length} ${t("web.panel_channels_sub", "channel strips")}`,
  },
    h("div", { class: "mix-strips" }, stripCards),
  );

  // Master & Export
  const masterPctVal = Math.round((m.master_gain ?? 1) * 100);
  const masterPct = h("b", {}, `${masterPctVal}%`);
  const masterRange = h("input", {
    type: "range", min: 0, max: 100, step: 1, value: masterPctVal,
    "aria-label": t("preview.master_vol", "Master Volume"),
    style: { "--fill": `${masterPctVal}%` },
  });
  masterRange.addEventListener("pointerdown", () => { ui.draggingMaster = true; });
  masterRange.addEventListener("input", () => {
    const v = Number(masterRange.value);
    masterPct.textContent = `${v}%`;
    masterRange.style.setProperty("--fill", `${v}%`);
    void act("mixer_set_master", v / 100);
  });
  masterRange.addEventListener("change", () => { ui.draggingMaster = false; });

  const meterL = makeMeterBar((m.master_peak_l || 0) * 100);
  const meterR = makeMeterBar((m.master_peak_r || 0) * 100);
  const clipPill = h("span", { class: `clip-pill ${m.clipped ? "on" : ""}` }, `● ${t("preview.clip_warn", "CLIP")}`);
  const exportBtn = h("button", {
    type: "button", class: "primary", style: { width: "100%", marginTop: "8px" },
    onclick: async () => {
      const res = await act("mixer_export", ui.exportFmt);
      if (res?.path) toast(t("preview.save_mix_done_fmt", "Custom mix saved: {path}", { path: res.path }));
    },
  }, t("preview.btn_save_mix", "Save Mix..."));

  const masterPanel = panel({
    title: t("web.panel_master", "Master"),
    sub: t("web.panel_master_sub", "bus & export"),
    tools: clipPill,
  },
    h("div", { class: "slider-row" }, h("label", {}, h("span", {}, t("preview.master_vol", "Master")), masterPct), masterRange),
    h("div", { class: "mix-lr" },
      h("span", {}, "L"), meterL.bar,
      h("span", {}, "R"), meterR.bar,
    ),
    h("div", { class: "mini" }, t("web.export_format_label", "Export codec")),
    select(ui.exportFmt, codecs, (v) => { ui.exportFmt = v; }, { style: { width: "100%" } }),
    exportBtn,
    h("button", {
      type: "button", style: { width: "100%", marginTop: "6px" }, disabled: !m.has_session || Boolean(m.exporting),
      title: t("web.master_mix_hint", "Render this balance to 32-bit float and open it in LAB with a suggested master chain"),
      onclick: async () => {
        const res = await act("mixer_send_to_lab");
        if (res?.path) {
          suggestWhenAnalyzed(res.path);
          window.__bsrNav?.("lab");
        }
      },
    }, t("web.btn_master_mix", "Master This Mix →")),
    h("div", { class: "mix-hint" }, t("web.mix_hint_ab", "Space: Play/Pause · Click waveform to seek · Double-click fader to reset")),
  );

  refs = {
    root,
    sig,
    lang: s.language,
    transportPh: transportPanel.querySelector(".ph"),
    playBtn,
    timeEl,
    playheadEl,
    loopRegionEl,
    abMixBtn,
    abOrigBtn,
    loopToggleInput,
    levelToggleInput,
    masterRange,
    masterPct,
    masterBarL: meterL.fill,
    masterBarR: meterR.fill,
    clipPill,
    exportBtn,
    strips: stripMap,
  };

  mount(root, transportPanel, channelsPanel, masterPanel);
}
