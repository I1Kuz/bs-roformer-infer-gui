// Mock backend for previewing the UI in a normal browser (no Python). Mirrors the AppController payloads.

import { MOCK_DSP_SCHEMA } from "./mock_dsp_schema.js";

export function createMock(push) {
  let verifyCancel = false;
  const models = [
    { id: "roformer-model-bs-roformer-sw-by-jarredou", name: "BS-RoFormer SW", architecture: "bs_roformer", category: "Multi-stem", stems: ["vocals", "drums", "bass", "guitar", "piano", "other"], installed: true, size_mb: 698, source: "builtin", favorite: true, recommended: ["multi_stem"], vram_gb: 5.5, author: "jarredou", notes: "6-stem BS-RoFormer.", download: "" },
    { id: "demucs.htdemucs_ft", name: "HTDemucs FT (4-Stem)", architecture: "htdemucs_ft", category: "Multi-stem", stems: ["drums", "bass", "other", "vocals"], installed: false, size_mb: 320, source: "builtin", favorite: false, recommended: ["multi_stem"], vram_gb: 3.5, author: "Meta", notes: "", download: "" },
    { id: "kim_melbandroformer", name: "Mel-Band RoFormer Kim", architecture: "mel_band_roformer", category: "Vocals", stems: ["vocals"], installed: true, size_mb: 870, source: "pymss", favorite: false, recommended: ["vocals"], vram_gb: 4.5, author: "Kimberley Jensen", notes: "Strong vocal model.", download: "" },
    { id: "local.my-vocal-model", name: "My Vocal RoFormer", architecture: "mel_band_roformer", category: "Custom / Local", stems: ["vocals", "other"], installed: true, size_mb: 410, source: "local", favorite: false, recommended: [], vram_gb: 4, author: "", notes: "", description: "Fine-tuned on my own stems.", download: "" },
    { id: "uvr-denoise", name: "UVR Denoise", architecture: "vr", category: "Denoise", stems: ["noise", "no noise"], installed: false, size_mb: 120, source: "pymss", favorite: false, recommended: ["denoise"], vram_gb: 2, author: "aufr33", notes: "", download: "" },
  ];
  const card = {
    id: models[0].id, name: models[0].name, architecture: "bs_roformer", backend: "pymss_engine", category: "Multi-stem", installed: true,
    stems: models[0].stems, export_stems: ["vocals", "drums", "bass", "other"],
    derived: [{ name: "instrumental", enabled: true }],
    presets: [{ id: "fast", label: "Fast" }, { id: "balanced", label: "Balanced" }, { id: "quality", label: "Quality (TTA)" }],
    active_preset: "balanced",
    params: [],
    common: { chunk: true, overlap: true, batch: true, tta: true },
    vram_estimate_gb: 5.5, tags: ["multi_stem"],
  };
  const jobs = [
    { id: "j1", file: "Intro.flac", input_file: "D:/Music/Album/Intro.flac", model_id: card.id, status: "Finished", phase: "finished", status_text: "Finished", progress: 1, progress_text: "100%", error: "", output_dir: "D:/Music/Album/separated", files: 5 },
    { id: "j2", file: "Signal_Lost.flac", input_file: "D:/Music/Album/Signal_Lost.flac", model_id: card.id, status: "Processing", phase: "separating", status_text: "Separating", progress: 0.58, progress_text: "58%", error: "", output_dir: "", files: 0 },
    { id: "j3", file: "Eclipse.wav", input_file: "D:/Music/Album/Eclipse.wav", model_id: card.id, status: "Pending", phase: "pending", status_text: "Pending", progress: 0, progress_text: "", error: "", output_dir: "", files: 0 },
    { id: "j4", file: "Broken_Tape.wav", input_file: "D:/Music/Album/Broken_Tape.wav", model_id: card.id, status: "Failed", phase: "failed", status_text: "Failed", progress: 0, progress_text: "", error: "Unsupported input", output_dir: "", files: 0 },
  ];
  const waveform = Array.from({ length: 72 }, (_, i) => Number((0.22 + 0.72 * Math.abs(Math.sin(i * 0.37) * Math.cos(i * 0.13))).toFixed(3)));
  const mixer = {
    loading: false, exporting: false, load_error: "", has_session: true, has_original: true,
    title: "Intro.flac", model_name: "BS-RoFormer SW", default_save_dir: "D:/Music/Album/separated",
    sample_rate: 44100, duration_sec: 184.5, position_sec: 32.4, playing: false, ab_mode: "mix",
    level_match: true, master_gain: 0.9, loop_enabled: false, loop_start_sec: null, loop_end_sec: null,
    attenuation_factor: 0.92, clipped: false, master_peak_l: 0.0, master_peak_r: 0.0,
    waveform_peaks: waveform,
    tracks: [
      { track_id: "stem:vocals", label: "vocals", kind: "stem", gain: 1.0, mute: false, solo: false, peak: 0.0 },
      { track_id: "stem:drums", label: "drums", kind: "stem", gain: 0.95, mute: false, solo: false, peak: 0.0 },
      { track_id: "stem:bass", label: "bass", kind: "stem", gain: 1.0, mute: false, solo: false, peak: 0.0 },
      { track_id: "stem:other", label: "other", kind: "stem", gain: 0.85, mute: false, solo: false, peak: 0.0 },
    ],
    warnings: [],
  };
  const sampleReport = {
    analysis_version: 1, file_path: "D:/Music/Album/Intro.flac", duration_sec: 184.5, sample_rate: 44100, channels: 2,
    integrated_lufs: -13.4, short_term_max_lufs: -9.8, lra_lu: 6.2, rms_dbfs: -15.9, sample_peak_dbfs: -0.4,
    true_peak_dbtp: -0.05, clipped_samples: 3, dc_offset: 0.0004, bpm: 124.0, bpm_confidence: 0.84,
    musical_key: "A minor", camelot_key: "8A", key_confidence: 0.78,
    leading_silence_sec: 0.12, trailing_silence_sec: 1.45, silence_spans: [[183.05, 184.5]],
    crest_factor_db: 5.1, plr_lu: 13.35, stereo_correlation: 0.71, stereo_width_ratio: 0.38,
    band_levels_db: [-11.8, -5.2, -6.9, -6.4, -15.1, -27.6], spectrum_bands: ["sub", "low", "low_mid", "high_mid", "presence", "air"],
    high_freq_rolloff_hz: 16020.0,
    warnings: ["clipping", "edge_silence", "over_compressed", "lossy_rolloff"], bpm_uncertain: false,
  };
  sampleReport.analysis_version = 2;
  const builtinChains = [
    {
      schema_version: 1, id: "clean_studio_vocal", name: "Clean Studio Vocal",
      description: "Extract vocals, remove room reverb and background noise, then normalize to -16 LUFS.",
      keep_intermediate: false, batch_by_stage: true, export_format: "WAV 24-bit", clipping_policy: "linear_attenuate", sample_rate_mode: "source", builtin: true,
      steps: [
        { kind: "separate", step_id: "extract_vocals", model_id: "roformer-model-bs-roformer-sw-by-jarredou", stem_selector: "vocals" },
        { kind: "separate", step_id: "denoise", model_id: "uvr-denoise", stem_selector: "no noise" },
        { kind: "dsp", step_id: "normalize_lufs", dsp: { operation: "loudness_normalize", params: { target_lufs: -16.0, true_peak_ceiling_dbtp: -1.0 } } },
      ],
    },
    {
      schema_version: 1, id: "demo_rescue", name: "Low-Quality MP3 / Demo Rescue",
      description: "Trim edge silence, clean sub-rumble, and normalize to -14 LUFS.",
      keep_intermediate: false, batch_by_stage: true, export_format: "WAV 24-bit", clipping_policy: "linear_attenuate", sample_rate_mode: "source", builtin: true,
      steps: [
        { kind: "dsp", step_id: "trim_silence", dsp: { operation: "trim_silence", params: { threshold_db: -50.0, pad_ms: 50.0, fade_ms: 15.0, mode: "both" } } },
        { kind: "dsp", step_id: "normalize_master", dsp: { operation: "loudness_normalize", params: { target_lufs: -14.0, true_peak_ceiling_dbtp: -1.0 } } },
      ],
    },
  ];
  const userChains = [];
  const lab = {
    analyzing: false, analysis_file: "D:/Music/Album/Intro.flac", analysis_error: "", report: sampleReport,
    dsp_running: false, dsp_error: "", last_dsp_output: "",
    chain_running: false, chain_progress: null, chain_name: "", chain_error: "", chain_results: [],
    lab_batch_by_stage: true, lab_keep_intermediate: false,
    output_folder: "D:/Music/Album/separated",
    dsp_operations: Object.keys(MOCK_DSP_SCHEMA.en.operations),
    master_running: false, master_error: "", last_master: null,
    delivery_profiles: MOCK_DSP_SCHEMA.en.delivery_profiles,
  };
  const addons = {
    installing: null, log: [], ffmpeg: false, uv: true,
    addons: [
      { id: "matchering", name: "Matchering 2.0", description: "Reference mastering: matches RMS, frequency response, peak amplitude and stereo width to a reference track.", license: "GPL-3.0", packages: ["matchering==2.0.6"], python: "3.11", operations: ["matchering_master"], size_mb: 120, homepage: "", needs_ffmpeg: false, notes: "", copyleft: true, state: "ready", error: "", path: "C:/Users/me/AppData/Local/BSRoFormer Studio/addons/matchering" },
      { id: "pedalboard", name: "Pedalboard (VST3 host)", description: "Spotify's audio plugin host: run your own VST3 effects as a LAB chain step.", license: "GPL-3.0", packages: ["pedalboard>=0.9,<1.0"], python: "3.11", operations: ["vst3_fx"], size_mb: 60, homepage: "", needs_ffmpeg: false, notes: "Plugins run out-of-process; a crashing plugin cannot take the app down.", copyleft: true, state: "not_installed", error: "", path: "C:/Users/me/AppData/Local/BSRoFormer Studio/addons/pedalboard" },
      { id: "audiosr", name: "AudioSR (48 kHz upscaler)", description: "Diffusion-based audio super-resolution: regenerates missing high frequencies of band-limited audio.", license: "MIT", packages: ["audiosr==0.0.7"], python: "3.10", operations: ["audiosr_upscale"], size_mb: 6500, homepage: "", needs_ffmpeg: true, notes: "Downloads PyTorch and ~6 GB of model weights on first use; GPU strongly recommended.", copyleft: false, state: "not_installed", error: "", path: "C:/Users/me/AppData/Local/BSRoFormer Studio/addons/audiosr" },
    ],
  };
  let addonCancel = false;
  const bench = {
    running: false,
    input_file: "D:/Music/Album/Intro.flac",
    warmup: true,
    keep_outputs: false,
    progress: null,
    error: "",
    available_models: models.map((m) => ({
      id: m.id,
      name: m.name,
      architecture: m.architecture,
      installed: m.installed,
      stems: m.stems,
    })),
    outcomes: [
      {
        model_id: models[0].id,
        model_name: models[0].name,
        status: "ok",
        error: "",
        device: "cuda:0",
        precision: "fp16",
        processing_time_sec: 14.82,
        rtf: 12.45,
        peak_vram_gb: 5.42,
        peak_ram_gb: 2.15,
        load_time_sec: 2.34,
        has_manifest: true,
      },
    ],
    history: [
      {
        model_id: models[0].id,
        model_name: models[0].name,
        preset_id: "balanced",
        device: "cuda:0",
        precision: "fp16",
        duration_sec: 184.5,
        processing_time_sec: 14.82,
        rtf: 12.45,
        peak_vram_gb: 5.42,
        peak_ram_gb: 2.15,
        load_time_sec: 2.34,
        gpu_name: "NVIDIA GeForce RTX 3060",
        created_at: "2026-12-10T12:00:00Z",
      },
    ],
  };
  const state = {
    worker: "online", boot_message: "", language: "en",
    languages: [{ code: "en", label: "English" }, { code: "uk", label: "Українська" }],
    hardware: { cuda: true, gpu: "NVIDIA GeForce RTX 3060", vram_gb: 12, label: "GPU: RTX 3060 (VRAM: 12.0 GB)" },
    settings: {
      input_folder: "D:/Music/Album", output_folder: "D:/Music/Album/separated", effective_output: "D:/Music/Album/separated",
      device: "cuda", vram_limit: 0, chunk_size_preset: "Big", overlap: 4, tta: false, batch_size: 1,
      export_format: "WAV 32-bit (Float)", sample_rate_mode: "model_native", conflict_policy: "new_run_dir", clipping_policy: "warn_only",
      offline_mode: false, precision: "auto", download_mirror: "auto",
    },
    choices: {
      device: ["auto", "cuda", "cpu"], export_format: ["MP3 320kbps", "WAV 16-bit", "WAV 24-bit", "WAV 32-bit (Float)", "FLAC"],
      sample_rate_mode: ["model_native", "source"], conflict_policy: ["new_run_dir", "skip_if_compatible"], clipping_policy: ["warn_only", "linear_attenuate"],
      download_mirror: ["auto", "huggingface", "modelscope"],
      chunk_size_preset: [{ key: "Auto", label: "Auto" }, { key: "Small", label: "Small (~3GB VRAM)" }, { key: "Medium", label: "Medium (~4GB VRAM)" }, { key: "Big", label: "Big (~6GB VRAM)" }, { key: "Huge", label: "Huge (~8+ GB VRAM)" }],
      precision: ["auto", "fp16", "fp32"],
    },
    model: card,
    queue: { running: true, preparing: false, counts: { pending: 1, done: 1, failed: 1 }, jobs },
    downloads: { active: null, fraction: 0, pending: [] },
    mixer,
    lab,
    bench,
  };
  const validateSpec = (spec) => {
    const missing = [];
    const step_statuses = (spec.steps || []).map((st) => {
      if (st.kind === "dsp") return { step_id: st.step_id, status: "ready", display_target: st.dsp?.operation || "dsp", error: "", resolved_model_id: "" };
      const m = models.find((x) => x.id === st.model_id);
      if (!m) return { step_id: st.step_id, status: "invalid", display_target: st.model_id, error: `Unknown model ${st.model_id}`, resolved_model_id: "" };
      if (!m.stems.includes(st.stem_selector) && st.stem_selector !== "instrumental") {
        return { step_id: st.step_id, status: "invalid", display_target: m.name, error: `Unknown stem ${st.stem_selector}`, resolved_model_id: m.id };
      }
      if (!m.installed && !missing.includes(m.id)) missing.push(m.id);
      return { step_id: st.step_id, status: m.installed ? "ready" : "missing", display_target: m.name, error: "", resolved_model_id: m.id };
    });
    const errors = step_statuses.filter((x) => x.status === "invalid").map((x) => x.error);
    return { valid: errors.length === 0, errors, warnings: missing.length ? [`Missing ${missing.length} model(s)`] : [], missing_model_ids: missing, step_statuses };
  };
  const chainsPayload = () => ({
    chains: [...builtinChains, ...userChains].map((c) => ({ ...c, validation: validateSpec(c) })),
    available_models: models.map((m) => ({ id: m.id, name: m.name, architecture: m.architecture, installed: m.installed, stems: m.stems, derived: m.stems.includes("vocals") ? ["instrumental"] : [] })),
    dsp_operations: lab.dsp_operations,
  });
  const ok = (data) => Promise.resolve({ ok: true, data: structuredClone(data) });
  const recount = () => {
    const c = { pending: 0, done: 0, failed: 0 };
    for (const j of state.queue.jobs) {
      if (j.status === "Pending") c.pending++;
      if (j.status === "Finished") c.done++;
      if (j.status === "Failed") c.failed++;
    }
    state.queue.counts = c;
  };
  setInterval(() => {
    const j = state.queue.jobs.find((x) => x.status === "Processing");
    if (!j || !state.queue.running) return;
    j.progress = Math.min(1, j.progress + 0.02);
    j.progress_text = `${Math.round(j.progress * 100)}%`;
    if (j.progress >= 1) Object.assign(j, { status: "Finished", phase: "finished", status_text: "Finished", files: 5 });
    const next = j.status === "Finished" ? state.queue.jobs.find((x) => x.status === "Pending") : null;
    if (next) Object.assign(next, { status: "Processing", phase: "separating", status_text: "Separating", progress: 0 });
    if (j.status === "Finished" && !next) state.queue.running = false;
    recount();
    push([{ kind: "job", payload: structuredClone(j) }, { kind: "queue", payload: structuredClone(state.queue) }]);
  }, 400);

  let phaseTick = 0;
  setInterval(() => {
    if (!mixer.playing || !mixer.has_session) return;
    phaseTick += 0.35;
    mixer.position_sec += 0.05;
    if (mixer.loop_enabled && mixer.loop_end_sec != null && mixer.position_sec >= mixer.loop_end_sec) {
      mixer.position_sec = mixer.loop_start_sec ?? 0;
    } else if (mixer.position_sec >= mixer.duration_sec) {
      mixer.position_sec = mixer.duration_sec;
      mixer.playing = false;
    }
    const soloActive = mixer.tracks.some((t) => t.solo);
    let maxP = 0;
    for (let i = 0; i < mixer.tracks.length; i++) {
      const tr = mixer.tracks[i];
      const audible = !tr.mute && (!soloActive || tr.solo);
      const val = mixer.playing && audible ? Math.min(1, (0.25 + 0.55 * Math.abs(Math.sin(phaseTick + i * 1.1))) * tr.gain * mixer.master_gain) : 0;
      tr.peak = Number(val.toFixed(3));
      if (tr.peak > maxP) maxP = tr.peak;
    }
    mixer.master_peak_l = Number((maxP * 0.96).toFixed(3));
    mixer.master_peak_r = Number((maxP * 0.92).toFixed(3));
    mixer.clipped = mixer.master_peak_l > 0.98;
    push([{ kind: "mixer", payload: structuredClone(mixer) }]);
  }, 50);

  return {
    get_state: () => ok(state),
    get_translations: () => ok({}),
    update_settings: (patch) => { Object.assign(state.settings, patch); if (patch.language) state.language = patch.language; return ok(state); },
    select_model: (id) => {
      const m = models.find((x) => x.id === id);
      Object.assign(card, { id: m.id, name: m.name, architecture: m.architecture, stems: m.stems, export_stems: m.stems, installed: m.installed });
      return ok(state);
    },
    apply_preset: (id) => { card.active_preset = id; return ok(state); },
    set_param: () => ok(state),
    reset_params: () => ok(state),
    set_export: (stems, derived) => {
      card.export_stems = stems;
      card.derived = card.derived.map((d) => ({ ...d, enabled: derived.includes(d.name) }));
      return ok(state);
    },
    list_models: () => ok({
      models: models.map((m) => ({
        ...m,
        storage_location: m.installed ? "managed" : "none",
        managed_mb: m.installed ? m.size_mb : 0,
        can_delete: Boolean(m.installed && m.source !== "local"),
      })),
      selected: card.id,
      cache_mb: models.filter((m) => m.installed).reduce((a, m) => a + m.size_mb, 0),
      local_architectures: ["mel_band_roformer", "bs_roformer", "mdx23c", "scnet", "bandit_v2", "bandit", "vr"],
    }),
    verify_model: (id) => {
      const m = models.find((x) => x.id === id);
      let frac = 0;
      verifyCancel = false;
      push([{ kind: "verify", payload: { kind: "started", model_id: id, fraction: 0, detail: "" } }]);
      const timer = setInterval(() => {
        if (verifyCancel) {
          clearInterval(timer);
          push([{ kind: "verify", payload: { kind: "done", model_id: id, name: m?.name, cancelled: true, message: "Integrity check cancelled." } }]);
          return;
        }
        frac = Math.min(1, frac + 0.07);
        const mb = Math.round((m?.size_mb || 100) * frac);
        push([{ kind: "verify", payload: { kind: "progress", model_id: id, fraction: frac, detail: `${Math.round(frac * 100)}% (${mb} / ${m?.size_mb || 100} MB)` } }]);
        if (frac >= 1) {
          clearInterval(timer);
          const damaged = id === "kim_melbandroformer";
          push([{ kind: "verify", payload: { kind: "done", model_id: id, name: m?.name, result: {
            model_id: id, status: damaged ? "corrupted" : "ok", ok: !damaged, damaged, can_redownload: damaged,
            message: damaged ? `${m?.name}: checksum mismatch\nmodel.ckpt — expected 3f2a…, got 9c41…` : `${m?.name}: all files verified (SHA-256 OK)`,
            catalog: structuredClone({ models, selected: card.id, cache_mb: 1568 }),
          } } }]);
        }
      }, 250);
      return ok({ model_id: id });
    },
    cancel_verify: () => { verifyCancel = true; return ok(null); },
    verify_status: () => ok({ model_id: null }),
    redownload_model: (id) => { state.downloads = { active: id, fraction: 0, pending: [] }; return ok({ model_id: id, catalog: { models, selected: card.id, cache_mb: 1568 } }); },
    update_local_model: (id, name, description) => {
      const m = models.find((x) => x.id === id);
      if (!m || m.source !== "local") return Promise.resolve({ ok: false, error: { code: "INVALID_TARGET", message: "Not an editable local model" } });
      Object.assign(m, { name, description });
      return ok({ model_id: id, catalog: { models, selected: card.id, cache_mb: 1568 } });
    },
    delete_model_cache: (id) => { const m = models.find((x) => x.id === id); if (m) m.installed = false; return ok({ model_id: id, freed_mb: m?.size_mb || 0 }); },
    pick_weights_file: () => ok({ weights_path: "D:/CustomModels/my_roformer.ckpt", suggested_name: "my_roformer", config_path: "D:/CustomModels/my_roformer.yaml" }),
    pick_config_file: () => ok({ config_path: "D:/CustomModels/my_roformer.yaml" }),
    match_local_config: () => ok({ matched: true, config_path: "D:/CustomModels/matched.yaml", source_model_name: "BS-RoFormer SW" }),
    import_local_model: (name, arch) => {
      const id = `local.${String(name || "custom").toLowerCase().replace(/[^a-z0-9]+/g, "_")}`;
      models.push({ id, name: name || "Custom", architecture: arch || "bs_roformer", category: "Custom / Local", stems: ["vocals", "instrumental"], installed: true, size_mb: 120, source: "local", favorite: false, recommended: [], vram_gb: 3.0, author: "", notes: "", download: "" });
      return ok({ model_id: id, catalog: null });
    },
    remove_local_model: (id) => { const i = models.findIndex((x) => x.id === id); if (i >= 0) models.splice(i, 1); return ok({ model_id: id }); },
    cleanup_storage: () => ok({ freed_mb: 0, catalog: null }),
    open_app_data: () => ok(null),
    toggle_favorite: (id) => { const m = models.find((x) => x.id === id); m.favorite = !m.favorite; return ok(m.favorite); },
    download_models: (ids) => {
      state.downloads = { active: ids[0], fraction: 0.2, pending: ids.slice(1) };
      setTimeout(() => {
        for (const id of ids) { const m = models.find((x) => x.id === id); if (m) m.installed = true; }
        state.downloads = { active: null, fraction: 0, pending: [] };
        push([{ kind: "download", payload: { kind: "done", outcome: "ok", model_id: ids[0], snapshot: structuredClone(state.downloads) } }]);
      }, 700);
      return ok(state.downloads);
    },
    cancel_download: () => { state.downloads = { active: null, fraction: 0, pending: [] }; return ok(null); },
    add_paths: () => ok({ added: 0, found: 0 }),
    start: () => { state.queue.running = true; return ok(state.queue); },
    stop: () => { state.queue.running = false; return ok(state.queue); },
    clear_finished: () => { state.queue.jobs = state.queue.jobs.filter((j) => !["Finished", "Failed", "Cancelled"].includes(j.status)); recount(); return ok(state.queue); },
    clear_all: () => { state.queue.jobs = []; recount(); return ok(state.queue); },
    prioritize_job: (id) => {
      const jobs = state.queue.jobs;
      const i = jobs.findIndex((j) => j.id === id);
      if (i < 0 || jobs[i].status !== "Pending") return Promise.resolve({ ok: false, error: { code: "INVALID_JOB_STATE", message: "Only pending jobs can be moved up" } });
      const [job] = jobs.splice(i, 1);
      const first = jobs.findIndex((j) => j.status === "Pending");
      jobs.splice(first < 0 ? jobs.length : first, 0, job);
      return ok(state.queue);
    },
    cancel_job: (id) => {
      const j = state.queue.jobs.find((x) => x.id === id);
      if (j && j.status === "Processing") Object.assign(j, { status: "Cancelled", phase: "cancelled", status_text: "Cancelled" });
      const next = state.queue.jobs.find((x) => x.status === "Pending");
      if (next) Object.assign(next, { status: "Processing", phase: "separating", status_text: "Separating", progress: 0 });
      recount();
      return ok(state.queue);
    },
    open_job_input: () => ok(null),
    reveal_job_input: () => ok(null),
    open_job_output: () => ok(null),
    remove_job: (id) => { state.queue.jobs = state.queue.jobs.filter((j) => j.id !== id); recount(); return ok(state.queue); },
    open_path: () => ok(null),
    pick_files: () => ok({ added: 0, found: 0 }),
    pick_input_folder: () => ok(state),
    pick_output_folder: () => ok(state),
    mixer_state: () => ok(mixer),
    mixer_open_job: (id) => { const j = state.queue.jobs.find((x) => x.id === id); if (j) { mixer.title = j.file; mixer.position_sec = 0; mixer.playing = false; } return ok(mixer); },
    mixer_open_manifest: () => { mixer.position_sec = 0; return ok(mixer); },
    mixer_play: () => { mixer.playing = true; return ok(mixer); },
    mixer_pause: () => { mixer.playing = false; return ok(mixer); },
    mixer_stop: () => { mixer.playing = false; mixer.position_sec = 0; return ok(mixer); },
    mixer_seek: (sec) => { mixer.position_sec = Math.max(0, Math.min(mixer.duration_sec, Number(sec) || 0)); return ok(mixer); },
    mixer_set_track: (tid, gain, mute, solo) => {
      const tr = mixer.tracks.find((t) => t.track_id === tid);
      if (tr) {
        if (gain != null) tr.gain = Number(gain);
        if (mute != null) tr.mute = Boolean(mute);
        if (solo != null) tr.solo = Boolean(solo);
      }
      return ok(mixer);
    },
    mixer_set_master: (g) => { mixer.master_gain = Math.max(0, Math.min(1, Number(g))); return ok(mixer); },
    mixer_set_ab: (mode) => { mixer.ab_mode = mode; return ok(mixer); },
    mixer_set_level_match: (en) => { mixer.level_match = Boolean(en); return ok(mixer); },
    mixer_set_loop: (en, s, e) => { mixer.loop_enabled = Boolean(en); mixer.loop_start_sec = s; mixer.loop_end_sec = e; return ok(mixer); },
    mixer_export: (fmt) => ok({ path: `D:/Music/Album/separated/${mixer.title}__custom_mix.wav`, format: fmt || "WAV 24-bit", peak: 0.89, attenuation: 1.0 }),
    lab_state: () => ok(lab),
    lab_pick_and_analyze: () => ok(lab),
    lab_analyze: (p) => { lab.analysis_file = p || lab.analysis_file; lab.report = sampleReport; return ok(lab); },
    lab_analyze_job: (id) => { const j = state.queue.jobs.find((x) => x.id === id); if (j) lab.analysis_file = j.input_file; lab.report = sampleReport; return ok(lab); },
    lab_list_chains: () => ok(chainsPayload()),
    lab_validate_chain: (spec) => ok({ ...validateSpec(spec), chain: spec }),
    lab_save_chain: (spec) => { const i = userChains.findIndex((c) => c.id === spec.id); const clean = { ...spec, builtin: false }; if (i >= 0) userChains[i] = clean; else userChains.push(clean); return ok(chainsPayload()); },
    lab_delete_chain: (cid) => { const i = userChains.findIndex((c) => c.id === cid); if (i >= 0) userChains.splice(i, 1); return ok(chainsPayload()); },
    lab_update_settings: (b, k) => { if (b != null) lab.lab_batch_by_stage = Boolean(b); if (k != null) lab.lab_keep_intermediate = Boolean(k); return ok(lab); },
    lab_run_quick_dsp: (p) => { mixer.title = (p || "Track").split(/[\\/]/).pop(); return ok({ output_path: "D:/Music/Album/separated/track__dsp.wav" }); },
    lab_run_chain: (spec) => {
      lab.chain_running = true;
      lab.chain_name = typeof spec === "string" ? spec : spec.name;
      lab.chain_progress = { step_index: 0, total_steps: 2, step_id: "step_1", track_index: 0, total_tracks: 1, message: "Running step 1..." };
      setTimeout(() => {
        lab.chain_running = false; lab.chain_progress = null;
        lab.chain_results = [{ index: 0, input_file: lab.analysis_file, input_name: "Intro.flac", final_output: "D:/Music/Album/separated/Intro__clean.wav", output_name: "Intro__clean.wav", manifest_path: "D:/Music/Album/separated/Intro__clean.chain_manifest.json", intermediates_count: 0, steps: [] }];
        push([{ kind: "lab", payload: structuredClone(lab) }]);
      }, 650);
      return ok(lab);
    },
    lab_pick_folder_and_run_chain: (spec, b, k) => ok({ ...lab, chain_name: spec.name || "Batch" }),
    lab_cancel: () => { lab.chain_running = false; lab.chain_progress = null; return ok(lab); },
    lab_open_result_in_mixer: () => ok(mixer),
    lab_dsp_schema: () => ok(MOCK_DSP_SCHEMA[state.language === "uk" ? "uk" : "en"]),
    lab_suggest_mastering: (profileId, allowAi) => {
      const prof = MOCK_DSP_SCHEMA.en.delivery_profiles.find((p) => p.id === profileId) || MOCK_DSP_SCHEMA.en.delivery_profiles[0];
      const steps = [];
      const reasons = [];
      if (allowAi) {
        steps.push({ kind: "separate", step_id: "delimit", model_id: "kim_melbandroformer", stem_selector: "vocals" });
        reasons.push({ code: "clipped_or_overcompressed", step_id: "delimit" });
      }
      steps.push({ kind: "dsp", step_id: "trim_silence", dsp: { operation: "trim_silence", params: { threshold_db: -55, pad_ms: 80, fade_ms: 20, mode: "both" } } });
      reasons.push({ code: "edge_silence", step_id: "trim_silence" });
      steps.push({ kind: "dsp", step_id: "mono_bass", dsp: { operation: "stereo_imager", params: { width: 1.0, mono_bass_hz: 110 } } });
      reasons.push({ code: "mono_bass", step_id: "mono_bass" });
      steps.push({ kind: "dsp", step_id: "limiter", dsp: { operation: "true_peak_limiter", params: { ceiling_dbtp: prof.ceiling_dbtp, target_lufs: prof.target_lufs, lookahead_ms: 5, release_ms: 80, oversample: 4 } } });
      reasons.push({ code: "delivery_target", step_id: "limiter" });
      return ok({ steps, reasons, profile: prof, unavailable_steps: allowAi ? ["apollo_restore"] : [] });
    },
    lab_check_delivery: (fmt, ceiling) => ok({ lossy_headroom_warning: String(fmt).toUpperCase().startsWith("MP3") && Number(ceiling) > -1 }),
    lab_pick_reference: () => ok({ path: "D:/Music/References/Reference_Master.flac" }),
    lab_pick_plugin: () => ok({ path: "C:/Program Files/Common Files/VST3/FabFilter Pro-Q 3.vst3" }),
    lab_stem_master_job: (jobId, profileId) => {
      const j = state.queue.jobs.find((x) => x.id === jobId);
      lab.master_running = true;
      lab.master_error = "";
      push([{ kind: "lab", payload: structuredClone(lab) }]);
      setTimeout(() => {
        lab.master_running = false;
        lab.last_master = {
          kind: "stem_master", output_path: `D:/Music/Album/separated/${(j?.file || "Track").replace(/\.[^.]+$/, "")}__stem_master.wav`,
          integrated_lufs: -14.1, true_peak_dbtp: -1.02, input_integrated_lufs: -17.3, duration_sec: 184.5,
          profile: MOCK_DSP_SCHEMA.en.delivery_profiles.find((p) => p.id === profileId) || null, stems: {},
        };
        mixer.title = j?.file || "Track";
        push([{ kind: "lab", payload: structuredClone(lab) }]);
      }, 1800);
      return ok({ output_path: "D:/Music/Album/separated/x__stem_master.wav", plan: {} });
    },
    lab_cancel_master: () => { lab.master_running = false; return ok(lab); },
    mixer_send_to_lab: () => {
      const path = `D:/Music/Album/separated/${mixer.title || "mix"}__mix_for_master.wav`;
      lab.analysis_file = path;
      lab.report = { ...sampleReport, file_path: path };
      setTimeout(() => push([{ kind: "lab", payload: structuredClone(lab) }]), 300);
      return ok({ path, lab });
    },
    addons_list: () => ok(addons),
    addons_install: (id) => {
      const a = addons.addons.find((x) => x.id === id);
      if (!a) return Promise.resolve({ ok: false, error: { code: "UNKNOWN_ADDON", message: `Unknown add-on: ${id}` } });
      a.state = "installing";
      addons.installing = id;
      addons.log = [];
      addonCancel = false;
      push([{ kind: "addon", payload: { kind: "started", addon_id: id } }]);
      const lines = [`$ uv venv --python ${a.python} --seed venv`, "Using CPython 3.11.9", "Creating virtual environment at: venv", `$ uv pip install ${a.packages.join(" ")}`, "Resolved 14 packages in 1.2s", "Downloaded 14 packages in 3.4s", "Installed 14 packages in 0.8s"];
      let i = 0;
      const timer = setInterval(() => {
        if (addonCancel) {
          clearInterval(timer);
          a.state = "not_installed"; addons.installing = null;
          push([{ kind: "addon", payload: { kind: "done", addon_id: id, ok: false, error: "" } }]);
          return;
        }
        if (i < lines.length) {
          addons.log.push(lines[i]);
          push([{ kind: "addon", payload: { kind: "progress", addon_id: id, line: lines[i] } }]);
          i++;
          return;
        }
        clearInterval(timer);
        a.state = "ready"; addons.installing = null;
        push([{ kind: "addon", payload: { kind: "done", addon_id: id, ok: true, error: "" } }]);
      }, 450);
      return ok(addons);
    },
    addons_cancel: () => { addonCancel = true; return ok(addons); },
    addons_uninstall: (id) => { const a = addons.addons.find((x) => x.id === id); if (a) a.state = "not_installed"; return ok(addons); },
    bench_state: () => ok(bench),
    bench_pick_input: () => ok(bench),
    bench_set_input: (p) => { bench.input_file = String(p || bench.input_file); return ok(bench); },
    bench_run: (modelIds, inputFile, warmup = true, keepOutputs = false) => {
      const ids = Array.isArray(modelIds) ? modelIds : [];
      if (inputFile) bench.input_file = String(inputFile);
      bench.warmup = Boolean(warmup);
      bench.keep_outputs = Boolean(keepOutputs);
      bench.running = true;
      bench.error = "";
      bench.outcomes = [];
      const firstName = models.find((m) => m.id === ids[0])?.name || ids[0] || "Model";
      bench.progress = { index: 0, total: Math.max(1, ids.length), model_name: firstName, stage: bench.warmup ? "warmup" : "measure" };
      setTimeout(() => {
        bench.running = false;
        bench.progress = null;
        bench.outcomes = ids.map((id, idx) => {
          const m = models.find((x) => x.id === id);
          const proc = Number((9.4 + idx * 4.1).toFixed(2));
          const row = {
            model_id: id,
            model_name: m?.name || id,
            status: "ok",
            error: "",
            device: "cuda:0",
            precision: "fp16",
            processing_time_sec: proc,
            rtf: Number((184.5 / proc).toFixed(2)),
            peak_vram_gb: Number((3.8 + idx * 1.1).toFixed(2)),
            peak_ram_gb: 1.95,
            load_time_sec: 1.85,
            has_manifest: bench.keep_outputs,
          };
          bench.history.unshift({ ...row, preset_id: "balanced", duration_sec: 184.5, gpu_name: "NVIDIA GeForce RTX 3060", created_at: new Date().toISOString() });
          return row;
        });
        push([{ kind: "bench", payload: structuredClone(bench) }]);
      }, 650);
      return ok(bench);
    },
    bench_cancel: () => { bench.running = false; bench.progress = null; return ok(bench); },
    bench_open_in_mixer: (id) => {
      const m = models.find((x) => x.id === id);
      mixer.title = `${bench.input_file.split(/[\\/]/).pop()} · ${m?.name || id}`;
      mixer.position_sec = 0;
      return ok(mixer);
    },
    bench_clear_history: () => { bench.history = []; return ok(bench); },
  };
}
