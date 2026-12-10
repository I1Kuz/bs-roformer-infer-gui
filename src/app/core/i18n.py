from dataclasses import dataclass
from enum import StrEnum
from typing import final


class AppLanguage(StrEnum):
    EN = "en"
    UK = "uk"


@final
@dataclass(frozen=True, slots=True)
class LoadingTranslations:
    initializing: str
    checking_env: str
    starting_worker: str
    detecting_hw: str
    fetching_registry: str
    worker_start_failed: str


@final
@dataclass(frozen=True, slots=True)
class FoldersTranslations:
    frame_title: str
    input_folder: str
    output_folder: str
    browse: str
    add_files: str
    rescan: str
    open_folder: str
    subfolder_per_track: str


@final
@dataclass(frozen=True, slots=True)
class ModelTranslations:
    frame_title: str
    change_model: str
    no_model: str
    category_prefix: str
    stems_prefix: str
    status_installed: str
    status_online: str
    err_no_model_selected: str


@final
@dataclass(frozen=True, slots=True)
class SettingsTranslations:
    frame_title: str
    device: str
    vram_limit: str
    chunk_size: str
    export_format: str
    overlap: str
    tta: str
    batch_size: str
    offline_mode: str
    sample_rate_mode: str
    conflict_policy: str
    clipping_policy: str
    speed: str
    quality: str
    help: str
    language: str
    precision: str
    precision_auto: str
    precision_fallback_fmt: str
    model_params: str
    preset: str
    preset_custom: str
    reset_params: str
    no_extra_params: str
    auto_value: str
    invalid_param_fmt: str
    export_label: str
    derived_suffix: str
    export_required_note: str
    export_nothing_selected: str
    param_segment_sec: str
    param_demucs_overlap: str
    param_shifts: str
    param_seed: str
    param_window_size: str
    param_aggression: str
    param_chunk_samples: str
    param_mdx_overlap: str
    param_scnet_overlap: str
    param_overlap_steps: str


@final
@dataclass(frozen=True, slots=True)
class QueueTranslations:
    frame_title: str
    col_file: str
    col_model: str
    col_status: str
    col_progress: str
    col_actions: str
    btn_add_files: str
    btn_add_folder: str
    btn_scan_folder: str
    btn_clear_finished: str
    btn_clear_all: str
    action_open_file: str
    action_open_folder: str
    action_reveal_input: str
    action_open_output: str
    action_listen: str
    action_analyze: str
    action_prioritize: str
    action_remove: str
    start_transform: str
    stop: str
    ready: str
    gpu_detecting: str
    gpu_prefix: str
    no_gpu: str
    empty_title: str
    empty_hint: str
    summary_fmt: str
    err_no_output_folder: str
    file_filter_audio: str
    select_files_title: str


@final
@dataclass(frozen=True, slots=True)
class StatusTranslations:
    pending: str
    processing: str
    downloading_model: str
    downloading: str
    transforming: str
    starting: str
    finished: str
    cancelled: str
    failed: str


@final
@dataclass(frozen=True, slots=True)
class ModelDialogTranslations:
    title: str
    search_label: str
    category_all: str
    only_installed: str
    cache_summary_fmt: str
    btn_open_cache: str
    col_installed: str
    col_name: str
    col_arch: str
    col_category: str
    col_stems: str
    col_size: str
    installed_yes: str
    installed_legacy: str
    installed_local: str
    installed_no: str
    details_title: str
    details_none: str
    detail_stems_fmt: str
    detail_presets_fmt: str
    detail_backend_ok: str
    detail_backend_missing: str
    detail_device_cuda: str
    detail_device_cpu_only: str
    detail_device_vram_warn: str
    detail_device_incompat: str
    detail_storage_managed: str
    detail_storage_legacy: str
    detail_storage_local_copy: str
    detail_storage_local_ref: str
    detail_storage_partial: str
    detail_storage_corrupted: str
    detail_storage_missing: str
    status_downloading_fmt: str
    status_download_done_fmt: str
    status_download_cancelled: str
    status_deleted_fmt: str
    download_err_title: str
    delete_err_title: str
    btn_download: str
    btn_cancel_download: str
    btn_delete_cache: str
    confirm_delete_title: str
    confirm_delete_body: str
    btn_import_local: str
    btn_remove_local: str
    confirm_remove_title: str
    confirm_remove_body: str
    btn_select: str
    btn_cancel: str
    arch_label: str
    only_recommended: str
    only_favorites: str
    col_fav: str
    mirror_label: str
    mirror_auto: str
    btn_clean_partials: str
    btn_clean_orphans: str
    btn_favorite: str
    btn_unfavorite: str
    btn_verify: str
    btn_cancel_verify: str
    btn_edit_local: str
    preset_label: str
    detail_author_fmt: str
    detail_published_fmt: str
    detail_notes_fmt: str
    detail_description_fmt: str
    detail_recommended_fmt: str
    detail_vram_estimate_fmt: str
    detail_vram_measured_fmt: str
    vram_source_estimate: str
    vram_source_measured: str
    detail_vram_hint: str
    task_vocals: str
    task_instrumental: str
    task_karaoke: str
    task_multi_stem: str
    task_six_stem: str
    task_de_reverb: str
    task_denoise: str
    task_restoration: str
    status_queue_fmt: str
    status_verifying_fmt: str
    verify_title: str
    verify_ok_fmt: str
    verify_unverifiable_fmt: str
    verify_corrupted_fmt: str
    verify_partial_fmt: str
    verify_missing_fmt: str
    verify_redownload_prompt: str
    verify_cancelled: str
    verify_err_title: str
    status_model_busy: str
    status_offline_no_download: str
    clean_partials_done_fmt: str
    clean_orphans_none: str
    confirm_orphans_title: str
    confirm_orphans_body: str
    clean_orphans_done_fmt: str
    disk_space_err_title: str
    edit_local_title: str
    edit_name_label: str
    edit_description_label: str
    btn_save: str
    btn_benchmark: str
    bench_title: str
    bench_input_label: str
    bench_browse: str
    bench_warmup: str
    bench_run: str
    bench_cancel: str
    bench_close: str
    bench_col_model: str
    bench_col_device: str
    bench_col_time: str
    bench_col_rtf: str
    bench_col_vram: str
    bench_col_ram: str
    bench_col_load: str
    bench_col_status: str
    bench_status_fmt: str
    bench_stage_warmup: str
    bench_stage_measure: str
    bench_done: str
    bench_cancelled: str
    bench_queue_busy: str
    bench_need_input: str
    bench_ok: str
    bench_note: str
    bench_keep_outputs: str
    bench_open_mixer: str


@final
@dataclass(frozen=True, slots=True)
class PreviewTranslations:
    frame_title: str
    btn_mixer: str
    btn_play: str
    btn_pause: str
    btn_stop: str
    btn_open_folder: str
    ab_mix: str
    ab_original: str
    level_match: str
    loop_ab: str
    loop_set_a: str
    loop_set_b: str
    loop_clear: str
    master_vol: str
    solo_short: str
    mute_short: str
    clip_warn: str
    btn_save_mix: str
    loading_tracks: str
    no_session: str
    atten_fmt: str
    save_mix_title: str
    save_mix_done_fmt: str
    err_title: str


@final
@dataclass(frozen=True, slots=True)
class LabTranslations:
    tab_separate: str
    tab_lab: str
    analyzer_frame: str
    track_lbl: str
    browse: str
    btn_analyze: str
    analyzing: str
    no_analysis: str
    metrics_fmt: str
    warn_clipping_fmt: str
    warn_dc: str
    warn_silence: str
    dsp_frame: str
    chk_trim: str
    chk_norm: str
    chk_hp: str
    chk_gate: str
    btn_apply_dsp: str
    dsp_running: str
    chains_frame: str
    preset_lbl: str
    btn_save_preset: str
    btn_delete_preset: str
    btn_add_model: str
    btn_add_dsp: str
    btn_move_up: str
    btn_move_down: str
    btn_remove_step: str
    col_step: str
    col_kind: str
    col_target: str
    col_stem_or_params: str
    col_status: str
    status_ready: str
    status_missing: str
    status_invalid: str
    btn_download_missing: str
    downloading_fmt: str
    chk_stage_by_stage: str
    chk_keep_intermediate: str
    out_dir_lbl: str
    btn_run_file: str
    btn_run_folder: str
    btn_cancel_chain: str
    btn_open_result_mixer: str
    save_preset_title: str
    save_preset_prompt: str
    err_title: str
    chain_done_fmt: str


@final
@dataclass(frozen=True, slots=True)
class LocalImportDialogTranslations:
    title: str
    model_name: str
    architecture: str
    weights_file: str
    config_file: str
    browse: str
    storage_policy: str
    policy_copy: str
    policy_reference: str
    security_note: str
    btn_import: str
    btn_cancel: str
    err_no_weights: str
    err_rejected_title: str
    err_failed_title: str
    btn_match_config: str
    match_running_fmt: str
    match_found_fmt: str
    match_none: str
    match_offline: str
    match_need_weights: str
    config_autofilled_fmt: str


@final
@dataclass(frozen=True, slots=True)
class HelpDialogTranslations:
    title: str
    subtitle: str
    btn_close: str
    tab_quickstart: str
    tab_settings: str
    tab_models: str
    tab_about: str
    quickstart_content: str
    settings_content: str
    models_content: str
    about_content: str


@final
@dataclass(frozen=True, slots=True)
class WebTranslations:
    nav_separate: str
    nav_mixer: str
    nav_lab: str
    nav_models: str
    nav_bench: str
    nav_settings: str
    nav_caption: str
    brand_caption: str
    panel_source: str
    panel_source_sub: str
    panel_engine: str
    panel_engine_sub: str
    panel_output: str
    panel_output_sub: str
    panel_system: str
    panel_now: str
    panel_downloads: str
    panel_queue: str
    panel_queue_sub: str
    drop_title: str
    drop_hint: str
    btn_add_files: str
    btn_add_folder: str
    btn_change_model: str
    btn_engage: str
    btn_stop: str
    btn_clear_finished: str
    btn_clear_all: str
    btn_browse: str
    btn_open: str
    btn_remove: str
    advanced_params: str
    stems_label: str
    format_label: str
    target_label: str
    input_label: str
    tracks_fmt: str
    queue_summary_fmt: str
    queue_empty: str
    worker_online: str
    worker_starting: str
    worker_offline: str
    device_label: str
    gpu_label: str
    vram_label: str
    now_idle: str
    models_search: str
    models_installed_only: str
    models_recommended: str
    models_favorites: str
    models_all_arch: str
    models_count_fmt: str
    btn_use_model: str
    btn_download: str
    btn_cancel: str
    btn_favorite: str
    btn_unfavorite: str
    status_installed: str
    status_online: str
    status_downloading: str
    status_active: str
    legacy_hint: str
    section_general: str
    section_processing: str
    section_output: str
    section_network: str
    animations: str
    saved: str
    boot_title: str
    error_title: str
    no_output_folder: str
    panel_transport: str
    panel_transport_sub: str
    panel_channels: str
    panel_channels_sub: str
    panel_master: str
    panel_master_sub: str
    panel_analysis: str
    panel_analysis_sub: str
    panel_chain: str
    panel_chain_sub: str
    panel_lab_run: str
    panel_lab_run_sub: str
    lufs_label: str
    lra_label: str
    true_peak_label: str
    rms_label: str
    bpm_label: str
    key_label: str
    silence_label: str
    diagnostics_label: str
    btn_pick_file: str
    btn_validate_chain: str
    export_format_label: str
    mix_hint_ab: str
    modal_cancel: str
    modal_confirm: str
    chain_custom_badge: str
    panel_bench_setup: str
    panel_bench_setup_sub: str
    panel_bench_results: str
    panel_bench_results_sub: str
    panel_bench_history: str
    panel_bench_history_sub: str
    bench_select_installed: str
    bench_select_all: str
    bench_clear_selection: str
    bench_clear_history: str
    bench_empty_outcomes: str
    bench_empty_history: str
    bench_models_label: str
    bench_ab_btn: str
    btn_verify: str
    btn_delete_cache: str
    btn_import_local: str
    btn_remove_local: str
    btn_clean_storage: str
    btn_help: str
    storage_label: str
    cache_total_fmt: str
    confirm_delete_title: str
    err_name_required: str
    btn_more: str
    action_stem_master: str
    addon_error: str
    addon_gpl_note: str
    addon_install_body: str
    addon_install_title: str
    addon_installed: str
    addon_installing: str
    addon_needs_ffmpeg: str
    addon_not_installed: str
    addon_ready: str
    addon_uninstall_body: str
    addons_hint: str
    addons_missing: str
    addons_no_uv: str
    addons_sub: str
    addons_title: str
    allow_ai_restore: str
    band_air: str
    band_high_mid: str
    band_low: str
    band_low_mid: str
    band_presence: str
    band_sub: str
    btn_apply: str
    btn_auto_suggest: str
    btn_install: str
    btn_listen_mixer: str
    btn_master_mix: str
    btn_reference: str
    btn_uninstall: str
    crest_label: str
    delivery_profile: str
    dsp_addon_needed: str
    dsp_defaults: str
    dsp_edit_title: str
    dsp_group_addons: str
    dsp_group_cleanup: str
    dsp_group_master: str
    dsp_off: str
    dsp_operation: str
    dsp_reset: str
    master_mix_hint: str
    open_addons: str
    panel_mastering: str
    panel_mastering_sub: str
    rolloff_label: str
    spectrum_label: str
    stem_mastering: str
    stereo_label: str
    suggest_needs_analysis: str
    suggest_title: str
    suggest_unavailable: str
    suggested_chain: str
    warn_lossy: str
    warn_lossy_headroom: str
    warn_over_compressed: str
    warn_phase: str
    warn_rumble: str
    reason_delimit: str
    reason_lossy: str
    reason_silence: str
    reason_rumble: str
    reason_tone: str
    reason_dynamic: str
    reason_phase: str
    reason_mono_bass: str
    reason_target: str


@final
@dataclass(frozen=True, slots=True)
class AppTranslations:
    app_title: str
    loading: LoadingTranslations
    folders: FoldersTranslations
    model: ModelTranslations
    settings: SettingsTranslations
    queue: QueueTranslations
    status: StatusTranslations
    model_dialog: ModelDialogTranslations
    local_import: LocalImportDialogTranslations
    help_dialog: HelpDialogTranslations
    preview: PreviewTranslations
    lab: LabTranslations
    web: WebTranslations


# ---------------------------------------------------------------------------
# English text & translations
# ---------------------------------------------------------------------------

_EN_QUICKSTART = """Welcome to BS-RoFormer Infer Studio!
High-performance desktop workstation for AI audio source separation.

1. Adding Audio Files:
   • Add Files: Click "Add Files..." to browse and queue specific audio files (.wav, .mp3, .flac, .ogg, .m4a, .aiff, .wma).
   • Input Folder: Choose an Input Folder and click "Rescan Folder" to automatically load all supported tracks.
   • Drag-and-Drop: Drag audio files or folders directly from Windows Explorer into the Queue panel.
   • Subfolders Option: Enable "Create a subfolder per track" to organize separated stems into neat subdirectories.

2. Model Selection:
   • Click "Change Model..." to select from 10 high-precision neural separation models:
     - Vocals & Instrumental (BS-RoFormer & Mel-Band RoFormer)
     - Karaoke (Lead vocal isolation while preserving background backing vocals)
     - De-Reverb (Acoustic room reflection & dry signal restoration)
     - Multi-Stem (Splitting into 4 or 6 discrete instrument stems: Vocals, Drums, Bass, etc.)
   • Automatic Download: Models download and verify automatically into local storage on first use.

3. Hardware & Quality Settings:
   • Device: CUDA (NVIDIA GPU with real-time VRAM detection) or CPU fallback.
   • VRAM Limit: 0 for Auto, or set a custom GB ceiling when running other GPU apps.
   • Chunk Size: Choose from Auto, Small (~3GB), Medium (~4GB), Big (~6GB), or Huge (~8+ GB).
   • Overlap Slider: Adjust cross-fade overlap from 2x (fastest throughput) to 8x (studio mastering fidelity).
   • Export Format: WAV 32-bit Float (maximum dynamic range), WAV 24-bit, WAV 16-bit, FLAC (lossless), or MP3 (320kbps).

4. Queue & Processing Controls:
   • Start / Stop: Click "Start Transform" to process the queue. Stop safely at any time.
   • Live Progress: Track percent progress, elapsed timer, and status (Pending, Downloading, Transforming, Finished, Failed).
   • Context Menu: Right-click any track in the queue to Open File, Show in Folder, Open Output Folder, Move to Top, or Remove.
   • Queue Management: Use "Clear Finished" or "Clear All" to maintain your queue.
   • Non-Blocking Engine: The interface remains completely responsive while the background worker processes audio.
"""

_EN_ABOUT = """BS-RoFormer Infer Studio
High-Performance Audio Source Separation Desktop Application

Author & Maintainer:
• I1Kuz
  GitHub: https://github.com/I1Kuz
  Project Repository: https://github.com/I1Kuz/bs-roformer-infer-gui

Original Model Architecture & Training:
• Band-Split RoFormer (BS-RoFormer):
  Wei-Tsung Lu et al. (ByteDance)
• PyTorch Architecture Implementation:
  Phil Wang (@lucidrains) — https://github.com/lucidrains/BS-RoFormer
• Model Checkpoints & Music Source Separation Training:
  Roman Solovyev (ZFTurbo) & Alexander Stempkovskiy
  Repository: https://github.com/ZFTurbo/Music-Source-Separation-Training
• High-Performance Inference Engine:
  OpenMirLab — https://github.com/openmirlab/bs-roformer-infer

User Interface & Desktop Host:
• pywebview + Microsoft Edge WebView2:
  PROPHETIC Studio Workspace (HTML/CSS/ES Modules)

Core Machine Learning & Audio Libraries:
• PyTorch & CUDA Toolkit:
  PyTorch Foundation — https://pytorch.org
• Torchaudio, SoundFile, Librosa, NumPy

License:
• GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
• Free and open-source software. If you run a modified version as a network service, you must offer its source code to its users.
"""

_EN_SETTINGS_GUIDE = """VRAM & Hardware:
• CUDA (NVIDIA): Recommended for best performance. Automatically selected when available.
• CPU Mode: Fallback if no supported GPU is detected.
• VRAM Limit: 0 means Auto. Set a custom limit (in GB) if sharing GPU with other apps.

Chunk Size Preset:
• Auto: Recommended. Automatically balances quality and VRAM safety.
• Small (~3GB VRAM): For GPUs with 4GB VRAM or less to prevent Out-Of-Memory errors.
• Medium (~4GB VRAM): Balanced speed and memory usage.
• Big (~6GB VRAM): Standard high-quality model resolution.
• Huge (~8+ GB VRAM): Maximum receptive field context for GPUs with 8GB+ VRAM.

Overlap (Overlap Factor):
• 2x (Fastest): Quickest processing with standard chunk boundaries.
• 4x (Balanced): Smooth blend between consecutive chunks; eliminates seams.
• 6x - 8x (High Quality): Maximum cross-fade fidelity for studio mastering.
"""

_EN_MODELS_GUIDE = """Separation Categories:
• Vocals & Instrumental: Separates lead/backing vocals from music accompaniment.
• Karaoke: Specifically isolates lead vocals while retaining background harmonies.
• De-Reverb: Cleans room acoustics and dry signals from echo-heavy recordings.
• Multi-Stem: Splitting into 4-6 individual tracks (Vocals, Drums, Bass, Guitar, Piano, Other).

Audio Export Formats:
• WAV 32-bit (Float): Lossless, 32-bit floating point. Highest dynamic range, zero clipping.
• WAV 24-bit: Professional uncompressed audio standard.
• WAV 16-bit: CD-quality standard uncompressed PCM.
• FLAC: Lossless compression, smaller file size with identical sound quality.
• MP3 320kbps: Compact compressed audio suitable for general listening.
"""

_EN_TRANSLATIONS = AppTranslations(
    app_title="BS-RoFormer Infer Studio",
    loading=LoadingTranslations(
        initializing="Initializing...",
        checking_env="Checking environment and dependencies...",
        starting_worker="Starting inference worker process...",
        detecting_hw="Detecting hardware capabilities...",
        fetching_registry="Fetching model registry...",
        worker_start_failed="Failed to start background worker process.",
    ),
    folders=FoldersTranslations(
        frame_title="Files & Folders",
        input_folder="Input Folder:",
        output_folder="Output Folder:",
        browse="Browse...",
        add_files="Add Files...",
        rescan="Rescan Folder",
        open_folder="Open in Explorer",
        subfolder_per_track="Create a subfolder per track",
    ),
    model=ModelTranslations(
        frame_title="Active Model",
        change_model="Change Model...",
        no_model="No model selected",
        category_prefix="Category:",
        stems_prefix="Stems:",
        status_installed="Installed",
        status_online="Auto-download",
        err_no_model_selected="Please select a separation model before adding or processing audio files.",
    ),
    settings=SettingsTranslations(
        frame_title="Inference Settings",
        device="Device:",
        vram_limit="VRAM Limit (GB, 0=auto):",
        chunk_size="Chunk Size:",
        export_format="Export Format:",
        overlap="Overlap:",
        tta="TTA",
        batch_size="Batch:",
        offline_mode="Offline",
        sample_rate_mode="Sample Rate:",
        conflict_policy="Conflicts:",
        clipping_policy="Clipping:",
        speed="Speed",
        quality="Quality",
        help="Help",
        language="Language:",
        precision='Precision:',
        precision_auto='Auto',
        precision_fallback_fmt='Precision {prec} is not available for this model/device; using Auto.',
        model_params='Model Parameters',
        preset='Preset:',
        preset_custom='Custom',
        reset_params='Reset',
        no_extra_params='No extra parameters for this model.',
        auto_value='Auto',
        invalid_param_fmt='Invalid value for {name}: {error}',
        export_label='Export:',
        derived_suffix='(derived)',
        export_required_note='(computed for derived output)',
        export_nothing_selected='Select at least one stem or derived output to export.',
        param_segment_sec='Segment (s)',
        param_demucs_overlap='Overlap',
        param_shifts='Shifts',
        param_seed='Seed (empty = random)',
        param_window_size='Window size',
        param_aggression='Aggression',
        param_chunk_samples='Chunk (samples)',
        param_mdx_overlap='Overlap steps',
        param_scnet_overlap='Overlap steps',
        param_overlap_steps='Overlap steps',
    ),
    queue=QueueTranslations(
        frame_title="Processing Queue",
        col_file="File",
        col_model="Model",
        col_status="Status",
        col_progress="Progress",
        col_actions="Actions",
        btn_add_files="Add Files...",
        btn_add_folder="Add Folder...",
        btn_scan_folder="Scan Folder",
        btn_clear_finished="Clear Finished",
        btn_clear_all="Clear All",
        action_open_file="Open File",
        action_open_folder="Open Folder",
        action_reveal_input="Show in Folder",
        action_open_output="Open Output Folder",
        action_listen="Listen / Stem Mixer",
        action_analyze="Analyze Track (Audio Lab)",
        action_prioritize="Move to Top",
        action_remove="Remove",
        start_transform="Start Transform",
        stop="Stop",
        ready="Ready",
        gpu_detecting="GPU: Detecting...",
        gpu_prefix="GPU: ",
        no_gpu="No compatible GPU (CPU mode)",
        empty_title="Queue is empty",
        empty_hint="Add audio files or scan input folder to start separation",
        summary_fmt="Total: {total}  |  Completed: {done}  |  Processing: {proc}  |  Pending: {pending}",
        err_no_output_folder="Please select an Output Folder before starting separation.",
        file_filter_audio="Audio Files",
        select_files_title="Select Audio Files",
    ),
    status=StatusTranslations(
        pending="Pending",
        processing="Processing",
        downloading_model="Downloading / Loading Model...",
        downloading="Downloading",
        transforming="Transforming",
        starting="Starting...",
        finished="Finished",
        cancelled="Cancelled",
        failed="Failed",
    ),
    model_dialog=ModelDialogTranslations(
        title="Model Hub",
        search_label="Search:",
        category_all="All",
        only_installed="Installed only",
        cache_summary_fmt="App Cache: {size}",
        btn_open_cache="Open Cache",
        col_installed="Installed",
        col_name="Name",
        col_arch="Arch",
        col_category="Category",
        col_stems="Stems",
        col_size="Size",
        installed_yes="Yes",
        installed_legacy="Yes (Legacy)",
        installed_local="Yes (Local)",
        installed_no="No (auto-download)",
        details_title="Model Details",
        details_none="Select a model to inspect stems, compatibility, and storage.",
        detail_stems_fmt="Stems: {stems}",
        detail_presets_fmt="Presets: {presets}",
        detail_backend_ok="Runtime ({backend}): Ready",
        detail_backend_missing="Runtime ({backend}): Unavailable",
        detail_device_cuda="GPU: CUDA Ready",
        detail_device_cpu_only="Device: CPU Only",
        detail_device_vram_warn="GPU: Low VRAM ({detail})",
        detail_device_incompat="Device: Incompatible ({detail})",
        detail_storage_managed="Storage: App Cache ({size})",
        detail_storage_legacy="Storage: Shared Legacy Cache (read-only)",
        detail_storage_local_copy="Storage: Local Store Copy ({size})",
        detail_storage_local_ref="Storage: External Local Reference",
        detail_storage_partial="Storage: Incomplete / Partial",
        detail_storage_corrupted="Storage: Checksum Mismatch (Re-download recommended)",
        detail_storage_missing="Storage: Not downloaded (auto-downloads when online)",
        status_downloading_fmt="Downloading {name}: {detail}",
        status_download_done_fmt="Downloaded and verified {name}.",
        status_download_cancelled="Download cancelled.",
        status_deleted_fmt="Deleted cached weights for {name} ({size} freed).",
        download_err_title="Download Failed",
        delete_err_title="Delete Failed",
        btn_download="Download",
        btn_cancel_download="Cancel Download",
        btn_delete_cache="Delete Weights",
        confirm_delete_title="Delete Cached Weights",
        confirm_delete_body="Delete cached weights for '{name}' ({size}) to free disk space?",
        btn_import_local="Import Local Model...",
        btn_remove_local="Remove Local",
        confirm_remove_title="Remove Local Model",
        confirm_remove_body="Remove local model '{name}' from registry? Original user files will not be deleted.",
        arch_label='Arch:',
        only_recommended='Recommended',
        only_favorites='Favorites',
        col_fav='★',
        mirror_label='Mirror:',
        mirror_auto='Auto',
        btn_clean_partials='Clean Partial',
        btn_clean_orphans='Clean Unused',
        btn_favorite='★ Favorite',
        btn_unfavorite='☆ Unfavorite',
        btn_verify='Verify',
        btn_cancel_verify='Cancel Verify',
        btn_edit_local='Edit Local...',
        btn_benchmark='Benchmark...',
        bench_title='Model Benchmark',
        bench_input_label='Test audio:',
        bench_browse='Browse...',
        bench_warmup='Warmup run (recommended)',
        bench_run='Run',
        bench_cancel='Stop',
        bench_close='Close',
        bench_col_model='Model',
        bench_col_device='Device / precision',
        bench_col_time='Time, s',
        bench_col_rtf='Speed (x realtime)',
        bench_col_vram='Peak VRAM, GB',
        bench_col_ram='Peak RAM, GB',
        bench_col_load='Load, s',
        bench_col_status='Status',
        bench_status_fmt='{idx}/{total}  {model}: {stage}',
        bench_stage_warmup='warmup',
        bench_stage_measure='measuring',
        bench_done='Benchmark finished.',
        bench_cancelled='Benchmark stopped.',
        bench_queue_busy='The processing queue is busy. Wait for it to finish before benchmarking.',
        bench_need_input='Choose a test audio file (30-60 s is enough).',
        bench_ok='OK',
        bench_note='Outputs go to a temporary folder and are deleted afterwards. Measured VRAM is used for compatibility checks.',
        bench_keep_outputs='Keep outputs for A/B listening (while open)',
        bench_open_mixer='Open in A/B Mixer',
        preset_label='Preset:',
        detail_author_fmt='Author: {author}',
        detail_published_fmt='Published: {date}',
        detail_notes_fmt='Notes: {notes}',
        detail_description_fmt='Description: {text}',
        detail_recommended_fmt='Recommended for: {tasks}',
        detail_vram_estimate_fmt='VRAM: ~{need:.1f} GB needed (estimate for {basis}); available {have:.1f} GB',
        detail_vram_measured_fmt='VRAM: {need:.1f} GB peak (measured on this GPU); available {have:.1f} GB',
        vram_source_estimate='estimate',
        vram_source_measured='measured',
        detail_vram_hint='Tip: lower chunk size / batch or use FP16 precision.',
        task_vocals='Vocals',
        task_instrumental='Instrumental',
        task_karaoke='Karaoke',
        task_multi_stem='4-Stem',
        task_six_stem='6-Stem',
        task_de_reverb='De-Reverb',
        task_denoise='De-Bleed / Denoise',
        task_restoration='Restoration',
        status_queue_fmt='Download queue: {count} waiting',
        status_verifying_fmt='Verifying {name}: {detail}',
        verify_title='Integrity Check',
        verify_ok_fmt='{name}: OK — all files match their SHA-256.',
        verify_unverifiable_fmt='{name}: weights OK (SHA-256). Some files have no catalog checksum and were checked by size/format only:\n{details}',
        verify_corrupted_fmt='{name}: CORRUPTED\n{details}',
        verify_partial_fmt='{name}: PARTIAL — some files are missing:\n{details}',
        verify_missing_fmt='{name}: not downloaded.',
        verify_redownload_prompt='Delete the damaged files and download the model again?',
        verify_cancelled='Integrity check cancelled.',
        verify_err_title='Integrity Check Failed',
        status_model_busy='This model is used by the processing queue; delete/verify are disabled until it finishes.',
        status_offline_no_download='Offline mode: downloads are disabled.',
        clean_partials_done_fmt='Removed {count} unfinished downloads ({size} freed).',
        clean_orphans_none='No unused cache folders found.',
        confirm_orphans_title='Clean Unused Cache',
        confirm_orphans_body='Delete {count} cache folders not used by any current model ({size})?\n\n{items}',
        clean_orphans_done_fmt='Removed unused cache ({size} freed).',
        disk_space_err_title='Not Enough Disk Space',
        edit_local_title='Edit Local Model',
        edit_name_label='Display Name:',
        edit_description_label='Description:',
        btn_save='Save',
        btn_select="Select",
        btn_cancel="Cancel",
    ),
    local_import=LocalImportDialogTranslations(
        title="Import Local Model",
        model_name="Model Name:",
        architecture="Architecture:",
        weights_file="Weights File:",
        config_file="YAML Config:",
        browse="Browse...",
        storage_policy="Storage Policy:",
        policy_copy="Copy to App Store",
        policy_reference="Reference (Verify SHA-256 on run)",
        security_note="Requires .safetensors or weights_only=True safe checkpoints (untrusted pickles are rejected).",
        btn_import="Import",
        btn_cancel="Cancel",
        err_no_weights="Please select a weights checkpoint file.",
        err_rejected_title="Import Rejected",
        btn_match_config='Match PyMSS Config...',
        match_running_fmt='Checking catalog config {index}/{total}: {name}',
        match_found_fmt="Compatible config found (from '{name}').",
        match_none='No catalog config loads this checkpoint (keys/shapes differ). Provide the YAML manually.',
        match_offline='Offline mode: config matching needs network access.',
        match_need_weights='Select a weights file first.',
        config_autofilled_fmt='Config found next to weights: {name}',
        err_failed_title="Import Failed",
    ),
    help_dialog=HelpDialogTranslations(
        title="Help & Documentation",
        subtitle="Band-Split RoFormer Audio Source Separation Studio",
        btn_close="Close",
        tab_quickstart="Quick Start",
        tab_settings="Audio & Quality",
        tab_models="Models & Formats",
        tab_about="About",
        quickstart_content=_EN_QUICKSTART,
        settings_content=_EN_SETTINGS_GUIDE,
        models_content=_EN_MODELS_GUIDE,
        about_content=_EN_ABOUT,
    ),
    preview=PreviewTranslations(
        frame_title="Audio Preview & Stem Mixer",
        btn_mixer="Stem Mixer",
        btn_play="Play",
        btn_pause="Pause",
        btn_stop="Stop",
        btn_open_folder="Open Result...",
        ab_mix="B: Stems Mix",
        ab_original="A: Original",
        level_match="Level Match",
        loop_ab="Loop",
        loop_set_a="Set A",
        loop_set_b="Set B",
        loop_clear="Clear",
        master_vol="Master:",
        solo_short="S",
        mute_short="M",
        clip_warn="CLIP",
        btn_save_mix="Save Mix...",
        loading_tracks="Decoding & aligning tracks...",
        no_session="Select a finished track in the queue (double-click) or open a result folder to listen.",
        atten_fmt="Atten ×{factor:.2f}",
        save_mix_title="Export Custom Mix",
        save_mix_done_fmt="Custom mix saved: {path}",
        err_title="Audio Player Error",
    ),
    lab=LabTranslations(
        tab_separate="Separate & Mix",
        tab_lab="AI Audio Lab",
        analyzer_frame="Track Analyzer & Quick DSP",
        track_lbl="Audio File:",
        browse="Browse...",
        btn_analyze="Analyze Track",
        analyzing="Analyzing...",
        no_analysis="Select an audio file or right-click a finished track in the queue -> Analyze.",
        metrics_fmt="LUFS: {lufs:.1f}  |  LRA: {lra:.1f} LU  |  True Peak: {tp:.1f} dBTP  |  BPM: {bpm:.1f}{bpm_q}  |  Key: {key} ({camelot})  |  Silence: {lead:.2f}s / {trail:.2f}s",
        warn_clipping_fmt="Clipping ({count} samples)",
        warn_dc="DC offset",
        warn_silence="Edge silence",
        dsp_frame="Quick DSP Fixes",
        chk_trim="Trim Silence",
        chk_norm="Normalize LUFS:",
        chk_hp="High-pass Hz:",
        chk_gate="Noise Gate dB:",
        btn_apply_dsp="Apply & Open in A/B Mixer",
        dsp_running="Applying DSP...",
        chains_frame="Multi-Step AI + DSP Chains",
        preset_lbl="Preset:",
        btn_save_preset="Save Preset...",
        btn_delete_preset="Delete",
        btn_add_model="+ AI Model Step",
        btn_add_dsp="+ DSP Step",
        btn_move_up="↑",
        btn_move_down="↓",
        btn_remove_step="Remove",
        col_step="Step",
        col_kind="Type",
        col_target="Model / Operation",
        col_stem_or_params="Stem / Parameters",
        col_status="Status",
        status_ready="Ready",
        status_missing="Not installed",
        status_invalid="Invalid",
        btn_download_missing="Download Missing Models",
        downloading_fmt="Downloading {model_id} ({pct:.0f}%)...",
        chk_stage_by_stage="Stage-by-Stage batch (faster VRAM)",
        chk_keep_intermediate="Keep intermediate steps (A/B compare)",
        out_dir_lbl="Output Folder:",
        btn_run_file="Run Chain on File",
        btn_run_folder="Run Chain on Folder...",
        btn_cancel_chain="Cancel Chain",
        btn_open_result_mixer="Open Final Result in A/B Mixer",
        save_preset_title="Save Chain Preset",
        save_preset_prompt="Enter preset name:",
        err_title="AI Audio Lab Error",
        chain_done_fmt="Chain finished: {count} track(s) -> {out_dir}",
    ),
    web=WebTranslations(
        nav_separate='Separate',
        nav_mixer='Mixer',
        nav_lab='Lab',
        nav_models='Models',
        nav_bench='Bench',
        nav_settings='Settings',
        nav_caption='Global navigator',
        brand_caption='Stem separation system',
        panel_source='Source',
        panel_source_sub='input matrix',
        panel_engine='Engine',
        panel_engine_sub='neural core',
        panel_output='Output',
        panel_output_sub='export grid',
        panel_system='System',
        panel_now='Now',
        panel_downloads='Downloads',
        panel_queue='Auxiliary panel',
        panel_queue_sub='process queue',
        drop_title='Drop audio here',
        drop_hint='or choose files / a folder',
        btn_add_files='Add files',
        btn_add_folder='Add folder',
        btn_change_model='Change model',
        btn_engage='Engage',
        btn_stop='Stop',
        btn_clear_finished='Clear finished',
        btn_clear_all='Clear all',
        btn_browse='Browse',
        btn_open='Open',
        btn_remove='Remove',
        advanced_params='Advanced parameters',
        stems_label='Stems',
        format_label='Format',
        target_label='Target',
        input_label='Input folder',
        tracks_fmt='{count} tracks queued',
        queue_summary_fmt='{pending} pending · {done} done · {failed} failed',
        queue_empty='Queue is empty. Drop audio files or a folder.',
        worker_online='Worker online',
        worker_starting='Starting worker',
        worker_offline='Worker offline',
        device_label='Device',
        gpu_label='GPU',
        vram_label='VRAM',
        now_idle='Idle',
        models_search='Search models',
        models_installed_only='Installed only',
        models_recommended='Recommended',
        models_favorites='Favorites',
        models_all_arch='All architectures',
        models_count_fmt='{shown} of {total} models',
        btn_use_model='Use model',
        btn_download='Download',
        btn_cancel='Cancel',
        btn_favorite='Favorite',
        btn_unfavorite='Unfavorite',
        status_installed='Installed',
        status_online='Online',
        status_downloading='Downloading',
        status_active='Active',
        legacy_hint='This section is still in the classic interface. Start the app with --ui=tk to use it.',
        section_general='General',
        section_processing='Processing',
        section_output='Output policies',
        section_network='Network',
        animations='Interface animations',
        saved='Saved',
        boot_title='System boot',
        error_title='Something went wrong',
        no_output_folder='Choose an output folder first.',
        panel_transport='Transport',
        panel_transport_sub='waveform & A/B deck',
        panel_channels='Stems',
        panel_channels_sub='channel strips',
        panel_master='Master',
        panel_master_sub='bus & export',
        panel_analysis='Analyzer',
        panel_analysis_sub='loudness & tonal metrics',
        panel_chain='Pipeline',
        panel_chain_sub='multi-step builder',
        panel_lab_run='Execute',
        panel_lab_run_sub='runner & results',
        lufs_label='Integrated LUFS',
        lra_label='Loudness Range',
        true_peak_label='True Peak',
        rms_label='RMS Level',
        bpm_label='Tempo (BPM)',
        key_label='Musical Key',
        silence_label='Edge Silence',
        diagnostics_label='Diagnostics',
        btn_pick_file='Choose file',
        btn_validate_chain='Validate',
        export_format_label='Export codec',
        mix_hint_ab='Space: Play/Pause · Drag or click wave to seek · Double-click fader to reset',
        modal_cancel='Cancel',
        modal_confirm='Add step',
        chain_custom_badge='Custom',
        panel_bench_setup='Setup',
        panel_bench_setup_sub='test audio & models',
        panel_bench_results='Results',
        panel_bench_results_sub='live comparison',
        panel_bench_history='History',
        panel_bench_history_sub='saved runs',
        bench_select_installed='Installed',
        bench_select_all='All',
        bench_clear_selection='Clear',
        bench_clear_history='Clear history',
        bench_empty_outcomes='Select one or more models and run a benchmark to compare speed and memory.',
        bench_empty_history='No saved benchmark measurements yet.',
        bench_models_label='Models',
        bench_ab_btn='A/B',
        btn_verify='Verify',
        btn_delete_cache='Delete cache',
        btn_import_local='Import local',
        btn_remove_local='Remove local',
        btn_clean_storage='Clean temp',
        btn_help='Help',
        storage_label='Storage',
        cache_total_fmt='Cache: {mb} MB',
        confirm_delete_title='Confirm Deletion',
        err_name_required='Enter a model name.',
        btn_more='More actions',
        action_stem_master='Stem Master (stem-by-stem)',
        addon_error='Error',
        addon_gpl_note='GPL-3.0: installed separately and run out-of-process; it is not bundled with the app.',
        addon_install_body='Download and install {name} (~{size} MB, license {license}) into an isolated environment? Packages: {packages}',
        addon_install_title='Install add-on',
        addon_installed='Add-on installed: {id}',
        addon_installing='Installing…',
        addon_needs_ffmpeg='Needs FFmpeg in PATH',
        addon_not_installed='Not installed',
        addon_ready='Ready',
        addon_uninstall_body='Remove {name} and its environment ({path})?',
        addons_hint='Add-ons unlock extra LAB steps: Matchering, VST3 plugins and AudioSR. Each lives in its own environment and can be removed at any time.',
        addons_missing='Install add-on(s) first: {list}',
        addons_no_uv='uv not found: falls back to python -m venv + pip (slower).',
        addons_sub='optional mastering engines',
        addons_title='Add-ons',
        allow_ai_restore='AI restoration steps',
        band_air='Air',
        band_high_mid='Hi-Mid',
        band_low='Low',
        band_low_mid='Lo-Mid',
        band_presence='Pres',
        band_sub='Sub',
        btn_apply='Apply',
        btn_auto_suggest='Auto-Suggest',
        btn_install='Install',
        btn_listen_mixer='Listen in Mixer',
        btn_master_mix='Master This Mix →',
        btn_reference='Match Reference…',
        btn_uninstall='Uninstall',
        crest_label='Crest / PLR',
        delivery_profile='Delivery',
        dsp_addon_needed='Needs the “{addon}” add-on (Models › Add-ons).',
        dsp_defaults='defaults',
        dsp_edit_title='Edit DSP Step',
        dsp_group_addons='Add-ons',
        dsp_group_cleanup='Clean-up',
        dsp_group_master='Mastering',
        dsp_off='off',
        dsp_operation='Operation',
        dsp_reset='Reset',
        master_mix_hint='Render this balance to 32-bit float and open it in LAB with a suggested master chain',
        open_addons='Open Add-ons',
        panel_mastering='Mastering',
        panel_mastering_sub='auto-suggest & reference',
        rolloff_label='HF roll-off',
        spectrum_label='Spectrum balance',
        stem_mastering='Stem mastering…',
        stereo_label='Correlation / Width',
        suggest_needs_analysis='Analyze a track first',
        suggest_title='Why these steps',
        suggest_unavailable='Skipped (model not in catalog): {steps}',
        suggested_chain='Suggested chain (not saved)',
        warn_lossy='Lossy high-cut',
        warn_lossy_headroom='MP3 export: keep the ceiling at -1 dBTP or lower to avoid clipping after encoding.',
        warn_over_compressed='Over-compressed',
        warn_phase='Phase problem',
        warn_rumble='Sub rumble',
        reason_delimit='Clipped or crushed: de-limit first',
        reason_lossy='Lossy high-cut: restore with Apollo',
        reason_silence='Silence at the edges',
        reason_rumble='DC offset or sub rumble',
        reason_tone='Tonal balance correction',
        reason_dynamic='Very dynamic: gentle glue',
        reason_phase='Out-of-phase stereo: narrow',
        reason_mono_bass='Mono low end',
        reason_target='Hit the delivery loudness',
    ),
)


# ---------------------------------------------------------------------------
# Ukrainian text & translations
# ---------------------------------------------------------------------------

_UK_QUICKSTART = """Ласкаво просимо до BS-RoFormer Infer Studio!
Високопродуктивна робоча станція для нейромережевого розділення аудіодоріжок.

1. Додавання аудіофайлів:
   • Додати файли: Натисніть «Додати файли...», щоб обрати окремі треки (.wav, .mp3, .flac, .ogg, .m4a, .aiff, .wma).
   • Вхідна папка: Вкажіть вхідну папку та натисніть «Оновити папку» для автоматичного додавання знайдених аудіофайлів.
   • Перетягування (Drag-and-Drop): Перетягуйте файли або цілі папки безпосередньо з Провідника Windows у список черги.
   • Підпапки: Увімкніть «Створювати окрему папку для кожного треку», щоб зберігати розділені доріжки у персональних підкаталогах.

2. Вибір нейромережевої моделі:
   • Натисніть «Змінити модель...», щоб обрати одну з 10 моделей:
     - Вокал та Інструментал (BS-RoFormer та Mel-Band RoFormer)
     - Караоке (ізоляція лід-вокалу зі збереженням бек-вокалу)
     - Де-реверберація (очищення запису від луни та акустики приміщення)
     - Мульти-трек (розподіл на 4 або 6 окремих доріжок: вокал, бас, ударні тощо)
   • Автозавантаження: Обрані моделі автоматично завантажуються та верифікуються при першому використанні.

3. Параметри заліза та якості:
   • Пристрій: CUDA (NVIDIA GPU з моніторингом VRAM) або резервний режим CPU.
   • Ліміт VRAM: 0 для автоматичного визначення, або вкажіть ліміт (у ГБ) для контролю споживання пам'яті.
   • Розмір чанка: Auto (адаптивний), Small (~3GB), Medium (~4GB), Big (~6GB) або Huge (~8+ GB).
   • Слайдер перекриття: Регулюйте від 2x (максимальна швидкість) до 8x (ідеальне студійне склеювання без артефактів).
   • Формат експорту: WAV 32-bit Float (максимальний динамічний діапазон), WAV 24-bit, WAV 16-bit, FLAC (без втрат) або MP3 (320 кбіт/с).

4. Черга та пакетна обробка:
   • Запуск та зупинка: Кнопка «Розпочати обробку» запускає чергу. Зупинити процес можна в будь-який момент без збоїв.
   • Моніторинг у реальному часі: Відстеження прогресу (%), таймера та статусу (В черзі, Завантаження, Обробка, Завершено, Помилка).
   • Контекстне меню: Клікніть правою кнопкою миші по треку для швидких дій (Відкрити файл, Показати у папці, Відкрити папку збереження, На початок черги або Видалити).
   • Керування чергою: Кнопки «Очистити завершені» та «Очистити все».
   • Асинхронний воркер: Інтерфейс ніколи не зависає та залишається чуйним, оскільки обробка виконується в окремому ізольованому процесі.
"""

_UK_ABOUT = """BS-RoFormer Infer Studio
Десктопна студія для нейромережевого розділення аудіодоріжок

Автор та розробник:
• I1Kuz
  GitHub: https://github.com/I1Kuz
  Репозиторій проекту: https://github.com/I1Kuz/bs-roformer-infer-gui

Оригінальна архітектура моделей та навчання:
• Архітектура Band-Split RoFormer (BS-RoFormer):
  Wei-Tsung Lu та співавтори (ByteDance)
• Реалізація архітектури на PyTorch:
  Phil Wang (@lucidrains) — https://github.com/lucidrains/BS-RoFormer
• Контрольні точки моделей та навчання Music Source Separation Training:
  Roman Solovyev (ZFTurbo) та Alexander Stempkovskiy
  Репозиторій: https://github.com/ZFTurbo/Music-Source-Separation-Training
• Високопродуктивний рушій інференсу:
  OpenMirLab — https://github.com/openmirlab/bs-roformer-infer

Користувацький інтерфейс та десктопна оболонка:
• pywebview + Microsoft Edge WebView2:
  Робоча станція PROPHETIC Studio (HTML/CSS/ES Modules)

Машинне навчання та аудіо-бібліотеки:
• PyTorch & CUDA Toolkit:
  PyTorch Foundation — https://pytorch.org
• Torchaudio, SoundFile, Librosa, NumPy

Ліцензія:
• GNU Affero General Public License v3.0 або новіша (AGPL-3.0-or-later)
• Вільне програмне забезпечення з відкритим вихідним кодом. Якщо ви запускаєте змінену версію як мережевий сервіс, ви зобов'язані надати її вихідний код користувачам цього сервісу.
"""

_UK_SETTINGS_GUIDE = """Відеопам'ять (VRAM) та обладнання:
• CUDA (NVIDIA): Рекомендується для максимальної швидкості (обирається автоматично).
• Режим CPU: Резервний режим, якщо сумісна відеокарта відсутня.
• Ліміт VRAM: 0 означає Авто. Вкажіть число (в ГБ) для обмеження виділення пам'яті.

Розмір чанка (Chunk Size):
• Auto: Рекомендовано. Автоматично підбирає розмір під відеопам'ять.
• Small (~3GB VRAM): Для відеокарт з 4GB VRAM або менше для запобігання помилкам пам'яті.
• Medium (~4GB VRAM): Збалансована швидкість та споживання пам'яті.
• Big (~6GB VRAM): Стандартний розмір чанка для високої якості.
• Huge (~8+ GB VRAM): Максимальне контекстне вікно для відеокарт від 8GB VRAM.

Перекриття (Overlap Factor):
• 2x (Швидко): Найшвидша обробка зі стандартним склеюванням чанків.
• 4x (Збалансовано): Плавне накладання сусідніх фрагментів, усуває стики.
• 6x - 8x (Висока якість): Максимальна точність крос-фейду для студійного зведення.
"""

_UK_MODELS_GUIDE = """Категорії розділення:
• Вокал та Інструментал: Відокремлює вокальну партію від інструментального супроводу.
• Караоке: Вирізає лід-вокал, зберігаючи бек-вокали та інструментал.
• Де-реверберація: Очищає сигнал від луни кімнати та зайвої реверберації.
• Мульти-трек: Розподіл на 4-6 окремих доріжок (вокал, бас, ударні, гітара, клавішні тощо).

Формати збереження:
• WAV 32-bit (Float): Без втрат, 32-бітний формат з плаваючою комою (максимальний динамічний діапазон).
• WAV 24-bit: Студійний нестиснений стандарт аудіо.
• WAV 16-bit: Стандартний нестиснений PCM-звук (якість Audio CD).
• FLAC: Стиснення без втрат якості (менший розмір файлу).
• MP3 320kbps: Компактне стиснене аудіо з бітрейтом 320 кбіт/с.
"""

_UK_TRANSLATIONS = AppTranslations(
    app_title="BS-RoFormer Infer Studio",
    loading=LoadingTranslations(
        initializing="Ініціалізація...",
        checking_env="Перевірка середовища та залежностей...",
        starting_worker="Запуск фонового процесу обробки...",
        detecting_hw="Визначення характеристик обладнання...",
        fetching_registry="Отримання списку моделей...",
        worker_start_failed="Не вдалося запустити фоновий процес обробки.",
    ),
    folders=FoldersTranslations(
        frame_title="Файли та папки",
        input_folder="Вхідна папка:",
        output_folder="Папка збереження:",
        browse="Огляд...",
        add_files="Додати файли...",
        rescan="Оновити папку",
        open_folder="Відкрити в Провіднику",
        subfolder_per_track="Створювати окрему папку для кожного треку",
    ),
    model=ModelTranslations(
        frame_title="Активна модель",
        change_model="Змінити модель...",
        no_model="Модель не обрано",
        category_prefix="Категорія:",
        stems_prefix="Доріжки:",
        status_installed="Встановлено",
        status_online="Автозавантаження",
        err_no_model_selected="Будь ласка, оберіть модель перед додаванням або обробкою аудіофайлів.",
    ),
    settings=SettingsTranslations(
        frame_title="Параметри обробки",
        device="Пристрій:",
        vram_limit="Ліміт VRAM (ГБ, 0=авто):",
        chunk_size="Розмір чанка:",
        export_format="Формат експорту:",
        overlap="Перекриття:",
        tta="TTA",
        batch_size="Пакет:",
        offline_mode="Офлайн",
        sample_rate_mode="Частота дискр.:",
        conflict_policy="Конфлікти:",
        clipping_policy="Кліпінг:",
        speed="Швидкість",
        quality="Якість",
        help="Довідка",
        language="Мова:",
        precision='Точність:',
        precision_auto='Авто',
        precision_fallback_fmt='Точність {prec} недоступна для цієї моделі/пристрою; використовується Авто.',
        model_params='Параметри моделі',
        preset='Пресет:',
        preset_custom='Власний',
        reset_params='Скинути',
        no_extra_params='Для цієї моделі немає додаткових параметрів.',
        auto_value='Авто',
        invalid_param_fmt='Неприпустиме значення {name}: {error}',
        export_label='Експорт:',
        derived_suffix='(похідна)',
        export_required_note='(обчислюється для похідної)',
        export_nothing_selected='Оберіть хоча б одну доріжку або похідну для експорту.',
        param_segment_sec='Сегмент (с)',
        param_demucs_overlap='Перекриття',
        param_shifts='Зсуви (shifts)',
        param_seed='Seed (порожньо = випадковий)',
        param_window_size='Розмір вікна',
        param_aggression='Агресивність',
        param_chunk_samples='Chunk (семпли)',
        param_mdx_overlap='Кроки перекриття',
        param_scnet_overlap='Кроки перекриття',
        param_overlap_steps='Кроки перекриття',
    ),
    queue=QueueTranslations(
        frame_title="Черга обробки",
        col_file="Файл",
        col_model="Модель",
        col_status="Статус",
        col_progress="Прогрес",
        col_actions="Дії",
        btn_add_files="Додати файли...",
        btn_add_folder="Додати папку...",
        btn_scan_folder="Сканувати папку",
        btn_clear_finished="Очистити завершені",
        btn_clear_all="Очистити все",
        action_open_file="Відкрити файл",
        action_open_folder="Відкрити папку",
        action_reveal_input="Показати у папці",
        action_open_output="Відкрити папку збереження",
        action_listen="Прослухати / Stem Mixer",
        action_analyze="Аналіз треку (Audio Lab)",
        action_prioritize="На початок черги",
        action_remove="Видалити",
        start_transform="Розпочати обробку",
        stop="Зупинити",
        ready="Готово",
        gpu_detecting="GPU: Визначення...",
        gpu_prefix="GPU: ",
        no_gpu="Сумісний GPU відсутній (режим CPU)",
        empty_title="Черга порожня",
        empty_hint="Додайте аудіофайли або оберіть вхідну папку для початку",
        summary_fmt="Усього: {total}  |  Завершено: {done}  |  В обробці: {proc}  |  В черзі: {pending}",
        err_no_output_folder="Будь ласка, оберіть папку збереження перед початком обробки.",
        file_filter_audio="Аудіофайли",
        select_files_title="Виберіть аудіофайли",
    ),
    status=StatusTranslations(
        pending="В черзі",
        processing="Обробка",
        downloading_model="Завантаження моделі...",
        downloading="Завантаження",
        transforming="Обробка звуку",
        starting="Запуск...",
        finished="Завершено",
        cancelled="Скасовано",
        failed="Помилка",
    ),
    model_dialog=ModelDialogTranslations(
        title="Model Hub — Каталог моделей",
        search_label="Пошук:",
        category_all="Усі",
        only_installed="Лише встановлені",
        cache_summary_fmt="Кеш моделей: {size}",
        btn_open_cache="Відкрити кеш",
        col_installed="Встановлено",
        col_name="Назва",
        col_arch="Архітектура",
        col_category="Категорія",
        col_stems="Доріжки",
        col_size="Розмір",
        installed_yes="Так",
        installed_legacy="Так (Legacy)",
        installed_local="Так (Локальна)",
        installed_no="Ні (автозавантаження)",
        details_title="Деталі моделі",
        details_none="Оберіть модель, щоб переглянути доріжки, сумісність та стан файлів.",
        detail_stems_fmt="Доріжки: {stems}",
        detail_presets_fmt="Пресети: {presets}",
        detail_backend_ok="Рушій ({backend}): Готовий",
        detail_backend_missing="Рушій ({backend}): Недоступний",
        detail_device_cuda="GPU: CUDA готова",
        detail_device_cpu_only="Пристрій: Лише CPU",
        detail_device_vram_warn="GPU: Мало VRAM ({detail})",
        detail_device_incompat="Пристрій: Несумісний ({detail})",
        detail_storage_managed="Сховище: Кеш програми ({size})",
        detail_storage_legacy="Сховище: Спільний legacy-кеш (лише читання)",
        detail_storage_local_copy="Сховище: Локальна копія ({size})",
        detail_storage_local_ref="Сховище: Зовнішнє локальне посилання",
        detail_storage_partial="Сховище: Неповне завантаження",
        detail_storage_corrupted="Сховище: Помилка контрольної суми (рекомендовано перезавантажити)",
        detail_storage_missing="Сховище: Не завантажено (автозавантаження онлайн)",
        status_downloading_fmt="Завантаження {name}: {detail}",
        status_download_done_fmt="Завантажено та перевірено: {name}.",
        status_download_cancelled="Завантаження скасовано.",
        status_deleted_fmt="Видалено кеш {name} (звільнено {size}).",
        download_err_title="Помилка завантаження",
        delete_err_title="Помилка видалення",
        btn_download="Завантажити",
        btn_cancel_download="Скасувати завантаження",
        btn_delete_cache="Видалити ваги",
        confirm_delete_title="Видалити кеш моделі",
        confirm_delete_body="Видалити завантажені ваги моделі '{name}' ({size}) зі сховища?",
        btn_import_local="Імпорт локальної моделі...",
        btn_remove_local="Видалити локальну",
        confirm_remove_title="Видалити локальну модель",
        confirm_remove_body="Видалити локальну модель '{name}' з реєстру? Ваші початкові файли не буде видалено.",
        arch_label='Архітектура:',
        only_recommended='Рекомендовані',
        only_favorites='Обрані',
        col_fav='★',
        mirror_label='Дзеркало:',
        mirror_auto='Авто',
        btn_clean_partials='Очистити незавершені',
        btn_clean_orphans='Очистити невикористане',
        btn_favorite='★ В обрані',
        btn_unfavorite='☆ Прибрати з обраних',
        btn_verify='Перевірити',
        btn_cancel_verify='Скасувати перевірку',
        btn_edit_local='Редагувати...',
        btn_benchmark='Бенчмарк...',
        bench_title='Бенчмарк моделей',
        bench_input_label='Тестове аудіо:',
        bench_browse='Огляд...',
        bench_warmup='Прогрівальний запуск (рекомендовано)',
        bench_run='Запустити',
        bench_cancel='Зупинити',
        bench_close='Закрити',
        bench_col_model='Модель',
        bench_col_device='Пристрій / точність',
        bench_col_time='Час, с',
        bench_col_rtf='Швидкість (x реального часу)',
        bench_col_vram='Пік VRAM, ГБ',
        bench_col_ram='Пік RAM, ГБ',
        bench_col_load='Завантаження, с',
        bench_col_status='Статус',
        bench_status_fmt='{idx}/{total}  {model}: {stage}',
        bench_stage_warmup='прогрів',
        bench_stage_measure='вимірювання',
        bench_done='Бенчмарк завершено.',
        bench_cancelled='Бенчмарк зупинено.',
        bench_queue_busy='Черга обробки зайнята. Дочекайтеся завершення перед бенчмарком.',
        bench_need_input='Оберіть тестовий аудіофайл (30–60 с достатньо).',
        bench_ok='OK',
        bench_note='Результати пишуться в тимчасову теку й видаляються. Виміряна VRAM використовується для перевірки сумісності.',
        bench_keep_outputs='Залишати результати для A/B-прослуховування',
        bench_open_mixer='Відкрити в A/B-мікшері',
        preset_label='Пресет:',
        detail_author_fmt='Автор: {author}',
        detail_published_fmt='Опубліковано: {date}',
        detail_notes_fmt='Примітки: {notes}',
        detail_description_fmt='Опис: {text}',
        detail_recommended_fmt='Рекомендовано для: {tasks}',
        detail_vram_estimate_fmt='VRAM: ~{need:.1f} ГБ потрібно (оцінка для {basis}); доступно {have:.1f} ГБ',
        detail_vram_measured_fmt='VRAM: пік {need:.1f} ГБ (виміряно на цьому GPU); доступно {have:.1f} ГБ',
        vram_source_estimate='оцінка',
        vram_source_measured='виміряно',
        detail_vram_hint='Порада: зменште chunk / batch або оберіть точність FP16.',
        task_vocals='Вокал',
        task_instrumental='Інструментал',
        task_karaoke='Караоке',
        task_multi_stem='4 доріжки',
        task_six_stem='6 доріжок',
        task_de_reverb='Видалення реверберації',
        task_denoise='Очищення / шумозаглушення',
        task_restoration='Відновлення',
        status_queue_fmt='Черга завантажень: {count} в очікуванні',
        status_verifying_fmt='Перевірка {name}: {detail}',
        verify_title='Перевірка цілісності',
        verify_ok_fmt='{name}: OK — усі файли збігаються з SHA-256.',
        verify_unverifiable_fmt='{name}: ваги OK (SHA-256). Деякі файли не мають контрольної суми в каталозі й перевірені лише за розміром/форматом:\n{details}',
        verify_corrupted_fmt='{name}: ПОШКОДЖЕНО\n{details}',
        verify_partial_fmt='{name}: НЕПОВНА — деяких файлів бракує:\n{details}',
        verify_missing_fmt='{name}: не завантажено.',
        verify_redownload_prompt='Видалити пошкоджені файли й завантажити модель знову?',
        verify_cancelled='Перевірку скасовано.',
        verify_err_title='Помилка перевірки',
        status_model_busy='Модель використовується чергою обробки; видалення/перевірка недоступні до завершення.',
        status_offline_no_download='Офлайн-режим: завантаження вимкнено.',
        clean_partials_done_fmt='Видалено {count} незавершених завантажень (звільнено {size}).',
        clean_orphans_none='Невикористаних папок кешу не знайдено.',
        confirm_orphans_title='Очищення невикористаного кешу',
        confirm_orphans_body='Видалити {count} папок кешу, які не використовує жодна поточна модель ({size})?\n\n{items}',
        clean_orphans_done_fmt='Невикористаний кеш видалено (звільнено {size}).',
        disk_space_err_title='Недостатньо місця на диску',
        edit_local_title='Редагування локальної моделі',
        edit_name_label='Назва:',
        edit_description_label='Опис:',
        btn_save='Зберегти',
        btn_select="Обрати",
        btn_cancel="Скасувати",
    ),
    local_import=LocalImportDialogTranslations(
        title="Імпорт локальної моделі",
        model_name="Назва моделі:",
        architecture="Архітектура:",
        weights_file="Файл ваг:",
        config_file="YAML-конфіг:",
        browse="Огляд...",
        storage_policy="Політика зберігання:",
        policy_copy="Копіювати в сховище програми",
        policy_reference="Посилання (перевірка SHA-256 при запуску)",
        security_note="Потрібні .safetensors або безпечні чекпоїнти weights_only=True (небезпечні pickle відхиляються).",
        btn_import="Імпортувати",
        btn_cancel="Скасувати",
        err_no_weights="Будь ласка, оберіть файл ваг моделі.",
        err_rejected_title="Імпорт відхилено",
        btn_match_config='Підібрати конфіг PyMSS...',
        match_running_fmt='Перевірка конфігу {index}/{total}: {name}',
        match_found_fmt="Знайдено сумісний конфіг (з '{name}').",
        match_none='Жоден конфіг каталогу не підходить до чекпоїнта (ключі/форми не збігаються). Вкажіть YAML вручну.',
        match_offline='Офлайн-режим: підбір конфігу потребує мережі.',
        match_need_weights='Спочатку оберіть файл ваг.',
        config_autofilled_fmt='Знайдено конфіг поруч із вагами: {name}',
        err_failed_title="Помилка імпорту",
    ),
    help_dialog=HelpDialogTranslations(
        title="Довідка та документація",
        subtitle="Студія розділення аудіодоріжок Band-Split RoFormer",
        btn_close="Закрити",
        tab_quickstart="Швидкий старт",
        tab_settings="Якість та звук",
        tab_models="Моделі та формати",
        tab_about="Про програму",
        quickstart_content=_UK_QUICKSTART,
        settings_content=_UK_SETTINGS_GUIDE,
        models_content=_UK_MODELS_GUIDE,
        about_content=_UK_ABOUT,
    ),
    preview=PreviewTranslations(
        frame_title="Прослуховування та Stem Mixer",
        btn_mixer="Stem Mixer",
        btn_play="Грати",
        btn_pause="Пауза",
        btn_stop="Стоп",
        btn_open_folder="Відкрити результат...",
        ab_mix="B: Мікс стемів",
        ab_original="A: Оригінал",
        level_match="Вирівн. гучності",
        loop_ab="Петля",
        loop_set_a="Точка A",
        loop_set_b="Точка B",
        loop_clear="Скинути",
        master_vol="Майстер:",
        solo_short="S",
        mute_short="M",
        clip_warn="CLIP",
        btn_save_mix="Зберегти мікс...",
        loading_tracks="Декодування та синхронізація доріжок...",
        no_session="Оберіть завершений трек у черзі (подвійний клік) або відкрийте папку з результатом.",
        atten_fmt="Ослабл. ×{factor:.2f}",
        save_mix_title="Експорт власного міксу",
        save_mix_done_fmt="Власний мікс збережено: {path}",
        err_title="Помилка аудіоплеєра",
    ),
    lab=LabTranslations(
        tab_separate="Розділення та мікшер",
        tab_lab="AI Audio Lab",
        analyzer_frame="Аналізатор треку та швидкий DSP",
        track_lbl="Аудіофайл:",
        browse="Огляд...",
        btn_analyze="Аналізувати трек",
        analyzing="Аналізується...",
        no_analysis="Оберіть аудіофайл або натисніть правою кнопкою на готовий трек у черзі -> Аналізувати.",
        metrics_fmt="LUFS: {lufs:.1f}  |  LRA: {lra:.1f} LU  |  True Peak: {tp:.1f} dBTP  |  BPM: {bpm:.1f}{bpm_q}  |  Key: {key} ({camelot})  |  Тиша: {lead:.2f}s / {trail:.2f}s",
        warn_clipping_fmt="Кліпінг ({count} семплів)",
        warn_dc="DC-зміщення",
        warn_silence="Тиша на краях",
        dsp_frame="Швидкі DSP-виправлення",
        chk_trim="Обрізати тишу",
        chk_norm="Нормалізувати LUFS:",
        chk_hp="ФВЧ (Гц):",
        chk_gate="Шумодав dB:",
        btn_apply_dsp="Застосувати та відкрити в A/B мікшері",
        dsp_running="Застосування DSP...",
        chains_frame="Багатокрокові AI + DSP ланцюги",
        preset_lbl="Пресет:",
        btn_save_preset="Зберегти пресет...",
        btn_delete_preset="Видалити",
        btn_add_model="+ Крок AI моделі",
        btn_add_dsp="+ Крок DSP",
        btn_move_up="↑",
        btn_move_down="↓",
        btn_remove_step="Видалити крок",
        col_step="Крок",
        col_kind="Тип",
        col_target="Модель / Операція",
        col_stem_or_params="Стем / Параметри",
        col_status="Статус",
        status_ready="Готово",
        status_missing="Не встановлено",
        status_invalid="Невірний",
        btn_download_missing="Завантажити відсутні моделі",
        downloading_fmt="Завантаження {model_id} ({pct:.0f}%)...",
        chk_stage_by_stage="Stage-by-Stage для папок (менше VRAM)",
        chk_keep_intermediate="Зберігати проміжні кроки (для A/B)",
        out_dir_lbl="Папка збереження:",
        btn_run_file="Запустити на файлі",
        btn_run_folder="Запустити на папці...",
        btn_cancel_chain="Скасувати ланцюг",
        btn_open_result_mixer="Відкрити фінал у A/B мікшері",
        save_preset_title="Зберегти пресет ланцюга",
        save_preset_prompt="Введіть назву пресету:",
        err_title="Помилка AI Audio Lab",
        chain_done_fmt="Ланцюг завершено: {count} трек(ів) -> {out_dir}",
    ),
    web=WebTranslations(
        nav_separate='Розділення',
        nav_mixer='Мікшер',
        nav_lab='Лабораторія',
        nav_models='Моделі',
        nav_bench='Бенчмарк',
        nav_settings='Налаштування',
        nav_caption='Глобальна навігація',
        brand_caption='Система розділення доріжок',
        panel_source='Джерело',
        panel_source_sub='вхідні файли',
        panel_engine='Рушій',
        panel_engine_sub='нейромережа',
        panel_output='Вихід',
        panel_output_sub='експорт',
        panel_system='Система',
        panel_now='Зараз',
        panel_downloads='Завантаження',
        panel_queue='Допоміжна панель',
        panel_queue_sub='черга обробки',
        drop_title='Перетягніть аудіо сюди',
        drop_hint='або оберіть файли / теку',
        btn_add_files='Додати файли',
        btn_add_folder='Додати теку',
        btn_change_model='Змінити модель',
        btn_engage='Запуск',
        btn_stop='Стоп',
        btn_clear_finished='Прибрати завершені',
        btn_clear_all='Очистити все',
        btn_browse='Огляд',
        btn_open='Відкрити',
        btn_remove='Прибрати',
        advanced_params='Розширені параметри',
        stems_label='Доріжки',
        format_label='Формат',
        target_label='Куди',
        input_label='Вхідна тека',
        tracks_fmt='{count} треків у черзі',
        queue_summary_fmt='{pending} очікують · {done} готово · {failed} помилок',
        queue_empty='Черга порожня. Перетягніть аудіофайли або теку.',
        worker_online='Воркер готовий',
        worker_starting='Запуск воркера',
        worker_offline='Воркер недоступний',
        device_label='Пристрій',
        gpu_label='GPU',
        vram_label='VRAM',
        now_idle='Очікування',
        models_search='Пошук моделей',
        models_installed_only='Лише встановлені',
        models_recommended='Рекомендовані',
        models_favorites='Обрані',
        models_all_arch='Усі архітектури',
        models_count_fmt='{shown} з {total} моделей',
        btn_use_model='Використати',
        btn_download='Завантажити',
        btn_cancel='Скасувати',
        btn_favorite='В обрані',
        btn_unfavorite='Прибрати з обраних',
        status_installed='Встановлено',
        status_online='Онлайн',
        status_downloading='Завантаження',
        status_active='Активна',
        legacy_hint='Цей розділ поки що є в класичному інтерфейсі. Запустіть застосунок з --ui=tk.',
        section_general='Загальні',
        section_processing='Обробка',
        section_output='Політики виводу',
        section_network='Мережа',
        animations='Анімації інтерфейсу',
        saved='Збережено',
        boot_title='Запуск системи',
        error_title='Щось пішло не так',
        no_output_folder='Спочатку оберіть вихідну теку.',
        panel_transport='Транспорт',
        panel_transport_sub='хвиля та A/B дека',
        panel_channels='Стеми',
        panel_channels_sub='канальні смуги',
        panel_master='Мастер',
        panel_master_sub='шина та експорт',
        panel_analysis='Аналізатор',
        panel_analysis_sub='гучність і тональність',
        panel_chain='Конвеєр',
        panel_chain_sub='конструктор кроків',
        panel_lab_run='Запуск',
        panel_lab_run_sub='прогрес і результати',
        lufs_label='Інтегр. LUFS',
        lra_label='Динамічний діапазон',
        true_peak_label='True Peak',
        rms_label='Рівень RMS',
        bpm_label='Темп (BPM)',
        key_label='Тональність',
        silence_label='Тиша на краях',
        diagnostics_label='Діагностика',
        btn_pick_file='Обрати файл',
        btn_validate_chain='Перевірити',
        export_format_label='Кодек експорту',
        mix_hint_ab='Пробіл: Грати/Пауза · Клік по хвилі: перемотка · Подвійний клік фейдера: скид',
        modal_cancel='Скасувати',
        modal_confirm='Додати крок',
        chain_custom_badge='Власний',
        panel_bench_setup='Налаштування',
        panel_bench_setup_sub='тестове аудіо та моделі',
        panel_bench_results='Результати',
        panel_bench_results_sub='порівняння запуску',
        panel_bench_history='Історія',
        panel_bench_history_sub='збережені виміри',
        bench_select_installed='Встановлені',
        bench_select_all='Усі',
        bench_clear_selection='Скинути',
        bench_clear_history='Очистити історію',
        bench_empty_outcomes='Оберіть одну чи кілька моделей та запустіть бенчмарк для порівняння швидкості та пам’яті.',
        bench_empty_history='Збережених вимірів бенчмарку ще немає.',
        bench_models_label='Моделі',
        bench_ab_btn='A/B',
        btn_verify='Перевірити',
        btn_delete_cache='Видалити кеш',
        btn_import_local='Імпорт моделі',
        btn_remove_local='Вилучити локальну',
        btn_clean_storage='Очистити кеш',
        btn_help='Довідка',
        storage_label='Сховище',
        cache_total_fmt='Кеш: {mb} МБ',
        confirm_delete_title='Підтвердження видалення',
        err_name_required='Вкажіть назву моделі.',
        btn_more='Інші дії',
        action_stem_master='Стем-мастеринг (по стемах)',
        addon_error='Помилка',
        addon_gpl_note='GPL-3.0: встановлюється окремо й працює в окремому процесі; не входить до складу застосунку.',
        addon_install_body='Завантажити та встановити {name} (~{size} МБ, ліцензія {license}) в ізольоване середовище? Пакети: {packages}',
        addon_install_title='Встановлення доповнення',
        addon_installed='Доповнення встановлено: {id}',
        addon_installing='Встановлення…',
        addon_needs_ffmpeg='Потрібен FFmpeg у PATH',
        addon_not_installed='Не встановлено',
        addon_ready='Готово',
        addon_uninstall_body='Видалити {name} разом із середовищем ({path})?',
        addons_hint='Доповнення відкривають додаткові кроки LAB: Matchering, VST3-плагіни та AudioSR. Кожне живе у власному середовищі й видаляється будь-коли.',
        addons_missing='Спершу встановіть доповнення: {list}',
        addons_no_uv='uv не знайдено: використовується python -m venv + pip (повільніше).',
        addons_sub='додаткові рушії мастерингу',
        addons_title='Доповнення',
        allow_ai_restore='Кроки ШІ-відновлення',
        band_air='Повітря',
        band_high_mid='Вис. сер.',
        band_low='Низ',
        band_low_mid='Низ. сер.',
        band_presence='Присут.',
        band_sub='Саб',
        btn_apply='Застосувати',
        btn_auto_suggest='Автопідбір',
        btn_install='Встановити',
        btn_listen_mixer='Слухати в мікшері',
        btn_master_mix='Мастеринг цього міксу →',
        btn_reference='Під референс…',
        btn_uninstall='Видалити',
        crest_label='Крест / PLR',
        delivery_profile='Призначення',
        dsp_addon_needed='Потрібне доповнення «{addon}» (Моделі › Доповнення).',
        dsp_defaults='типові',
        dsp_edit_title='Редагувати DSP-крок',
        dsp_group_addons='Доповнення',
        dsp_group_cleanup='Очищення',
        dsp_group_master='Мастеринг',
        dsp_off='вимк.',
        dsp_operation='Операція',
        dsp_reset='Скинути',
        master_mix_hint='Зрендерити цей баланс у 32-bit float і відкрити в LAB із запропонованим ланцюгом мастерингу',
        open_addons='Відкрити доповнення',
        panel_mastering='Мастеринг',
        panel_mastering_sub='автопідбір і референс',
        rolloff_label='Спад ВЧ',
        spectrum_label='Спектральний баланс',
        stem_mastering='Стем-мастеринг…',
        stereo_label='Кореляція / ширина',
        suggest_needs_analysis='Спершу проаналізуйте трек',
        suggest_title='Чому ці кроки',
        suggest_unavailable='Пропущено (моделі немає в каталозі): {steps}',
        suggested_chain='Запропонований ланцюг (не збережено)',
        warn_lossy='Зріз ВЧ стиснення',
        warn_lossy_headroom='Експорт у MP3: тримайте стелю на -1 dBTP або нижче, щоб уникнути кліпінгу після кодування.',
        warn_over_compressed='Перетиснуто',
        warn_phase='Проблема з фазою',
        warn_rumble='Гул у сабі',
        reason_delimit='Кліпінг або пересжаття: спершу де-лімітинг',
        reason_lossy='Зріз ВЧ від стиснення: відновлення Apollo',
        reason_silence='Тиша на краях',
        reason_rumble='DC-зсув або гул у сабі',
        reason_tone='Корекція тонального балансу',
        reason_dynamic="Дуже динамічно: м'яке склеювання",
        reason_phase='Протифазне стерео: звузити',
        reason_mono_bass='Моно на низах',
        reason_target='Цільова гучність для платформи',
    ),
)

_TRANSLATIONS: dict[str, AppTranslations] = {
    AppLanguage.EN: _EN_TRANSLATIONS,
    AppLanguage.UK: _UK_TRANSLATIONS,
}

LANGUAGE_DISPLAY_NAMES: dict[str, str] = {
    AppLanguage.EN: "English",
    AppLanguage.UK: "Українська",
}

_current_lang: str = AppLanguage.EN


def get_translations(lang: str | None = None) -> AppTranslations:
    """Returns the translation bundle for the given or current language."""
    target = lang or _current_lang
    return _TRANSLATIONS.get(target, _EN_TRANSLATIONS)


def set_current_language(lang: str) -> None:
    """Sets the active application language."""
    global _current_lang
    if lang in _TRANSLATIONS:
        _current_lang = lang


def get_current_language() -> str:
    """Returns the active application language code."""
    return _current_lang
