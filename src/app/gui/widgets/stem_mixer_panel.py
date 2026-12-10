"""Embedded Audio Preview, A/B Comparison & Multi-Stem Mixer panel for MainWindow."""

from __future__ import annotations

import contextlib
import queue
import threading
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, final

from app.audio_engine.client import AudioPlayerClient
from app.audio_engine.contracts import (
    MAX_TRACK_GAIN,
    AbMode,
    MixerLoadedInfo,
    MixerSessionRequest,
    PlayerTelemetry,
    TrackSource,
    build_session_from_manifest,
)
from app.core.i18n import get_translations
from app.gui.styles import (
    COLOR_ACCENT_BLUE,
    COLOR_BG_INPUT,
    COLOR_STATUS_DANGER,
    COLOR_STATUS_SUCCESS,
    COLOR_STATUS_WARNING,
    COLOR_TEXT_MUTED,
)
from app.inference.protocol import AudioExportFormat

_WAVE_HEIGHT = 44


def format_timecode(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60.0)
    rem = sec - mins * 60.0
    return f"{mins:02d}:{rem:04.1f}"


@dataclass(slots=True)
class _StripWidgets:
    track_id: str
    solo_var: tk.BooleanVar
    mute_var: tk.BooleanVar
    gain_var: tk.DoubleVar
    pct_var: tk.StringVar
    meter: ttk.Progressbar
    btn_solo: ttk.Button
    btn_mute: ttk.Button


@final
class StemMixerPanel(ttk.LabelFrame):
    """Thin-GUI dockable preview player & multi-stem mixer powered by AudioPlayerClient."""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        client: AudioPlayerClient,
        initial_master_volume: float = 1.0,
        initial_level_match: bool = True,
        on_settings_changed: Callable[[float, bool], None] | None = None,
        on_close_requested: Callable[[], None] | None = None,
    ) -> None:
        pt = get_translations().preview
        super().__init__(parent, text=pt.frame_title, padding=(10, 6))
        self.client: AudioPlayerClient = client
        self._on_settings_changed: Callable[[float, bool], None] | None = on_settings_changed
        self._on_close_requested: Callable[[], None] | None = on_close_requested

        self._async_results: queue.Queue[tuple[str, int, Any]] = queue.Queue()
        self._load_seq: int = 0
        self._closing: bool = False
        self._playing: bool = False
        self._ab_mode: AbMode = "mix"
        self._has_original: bool = False
        self._duration_sec: float = 0.0
        self._position_sec: float = 0.0
        self._waveform_peaks: tuple[float, ...] = ()
        self._loop_start_sec: float | None = None
        self._loop_end_sec: float | None = None
        self._strips: dict[str, _StripWidgets] = {}
        self._active_title: str = ""
        self._active_model: str = ""
        self._default_save_dir: str = ""

        # --- Top metadata & actions row ------------------------------------
        top = ttk.Frame(self)
        top.pack(fill="x")
        self.header_var: tk.StringVar = tk.StringVar(value=pt.no_session)
        ttk.Label(top, textvariable=self.header_var, font=("TkDefaultFont", 9, "bold")).pack(side="left")
        self.atten_var: tk.StringVar = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.atten_var, foreground=COLOR_STATUS_WARNING, font=("TkDefaultFont", 8)).pack(
            side="left", padx=(8, 0)
        )
        self.clip_var: tk.StringVar = tk.StringVar(value="")
        self.clip_lbl: ttk.Label = ttk.Label(
            top, textvariable=self.clip_var, foreground=COLOR_STATUS_DANGER, font=("TkDefaultFont", 8, "bold")
        )
        self.clip_lbl.pack(side="left", padx=(8, 0))

        self.btn_close: ttk.Button = ttk.Button(top, text="✕", width=3, command=self._request_close)
        self.btn_close.pack(side="right", padx=(4, 0))
        self.btn_open_folder: ttk.Button = ttk.Button(
            top, text=pt.btn_open_folder, style="Compact.TButton", command=self._on_open_manifest
        )
        self.btn_open_folder.pack(side="right", padx=(4, 0))
        self.btn_save_mix: ttk.Button = ttk.Button(
            top, text=pt.btn_save_mix, style="Compact.TButton", command=self._on_save_mix, state="disabled"
        )
        self.btn_save_mix.pack(side="right")

        # --- Waveform Canvas scrubber --------------------------------------
        wave_row = ttk.Frame(self)
        wave_row.pack(fill="x", pady=(6, 4))
        self.wave_canvas: tk.Canvas = tk.Canvas(
            wave_row,
            height=_WAVE_HEIGHT,
            bg=COLOR_BG_INPUT,
            highlightthickness=0,
            cursor="hand2",
        )
        self.wave_canvas.pack(side="left", fill="x", expand=True)
        _ = self.wave_canvas.bind("<Configure>", lambda _e: self._redraw_waveform())
        _ = self.wave_canvas.bind("<Button-1>", self._on_wave_seek)
        _ = self.wave_canvas.bind("<B1-Motion>", self._on_wave_seek)

        self.time_var: tk.StringVar = tk.StringVar(value="00:00.0 / 00:00.0")
        ttk.Label(wave_row, textvariable=self.time_var, width=15, anchor="e").pack(side="right", padx=(8, 0))

        # --- Transport + A/B + Loop + Master -------------------------------
        ctrl = ttk.Frame(self)
        ctrl.pack(fill="x", pady=(0, 6))

        self.btn_play: ttk.Button = ttk.Button(ctrl, text=f"▶ {pt.btn_play}", width=9, command=self._toggle_play, state="disabled")
        self.btn_play.pack(side="left", padx=(0, 4))
        self.btn_stop: ttk.Button = ttk.Button(ctrl, text=f"⏹ {pt.btn_stop}", width=8, command=self._stop_playback, state="disabled")
        self.btn_stop.pack(side="left", padx=(0, 8))

        self.btn_ab: ttk.Button = ttk.Button(ctrl, text=pt.ab_mix, width=16, command=self._toggle_ab, state="disabled")
        self.btn_ab.pack(side="left", padx=(0, 8))

        self.level_match_var: tk.BooleanVar = tk.BooleanVar(value=bool(initial_level_match))
        self.chk_level_match: ttk.Checkbutton = ttk.Checkbutton(
            ctrl, text=pt.level_match, variable=self.level_match_var, command=self._on_level_match_changed
        )
        self.chk_level_match.pack(side="left", padx=(0, 8))

        self.loop_var: tk.BooleanVar = tk.BooleanVar(value=False)
        self.chk_loop: ttk.Checkbutton = ttk.Checkbutton(
            ctrl, text=pt.loop_ab, variable=self.loop_var, command=self._on_loop_changed
        )
        self.chk_loop.pack(side="left", padx=(0, 2))
        self.btn_loop_a: ttk.Button = ttk.Button(ctrl, text=pt.loop_set_a, width=6, command=self._mark_loop_a, state="disabled")
        self.btn_loop_a.pack(side="left", padx=1)
        self.btn_loop_b: ttk.Button = ttk.Button(ctrl, text=pt.loop_set_b, width=6, command=self._mark_loop_b, state="disabled")
        self.btn_loop_b.pack(side="left", padx=1)
        self.btn_loop_clr: ttk.Button = ttk.Button(ctrl, text=pt.loop_clear, width=6, command=self._clear_loop, state="disabled")
        self.btn_loop_clr.pack(side="left", padx=(1, 8))

        master_box = ttk.Frame(ctrl)
        master_box.pack(side="right")
        self.lbl_master: ttk.Label = ttk.Label(master_box, text=pt.master_vol)
        self.lbl_master.pack(side="left", padx=(0, 4))
        self.master_var: tk.DoubleVar = tk.DoubleVar(value=max(0.0, min(1.0, float(initial_master_volume))) * 100.0)
        self.master_scale: ttk.Scale = ttk.Scale(
            master_box, from_=0.0, to=100.0, variable=self.master_var, length=90, command=self._on_master_moved
        )
        self.master_scale.pack(side="left")

        # --- Per-stem mixer strips grid ------------------------------------
        self.strips_frame: ttk.Frame = ttk.Frame(self)
        self.strips_frame.pack(fill="x")

        _ = self.bind_all("<Tab>", self._maybe_shortcut_ab, add=True)

    def _maybe_shortcut_ab(self, event: tk.Event[Any]) -> str | None:
        # Only intercept Tab when focus is inside StemMixerPanel (not while tabbing main settings).
        w = event.widget
        if isinstance(w, tk.Widget) and str(w).startswith(str(self)) and self._has_original:
            self._toggle_ab()
            return "break"
        return None

    # ------------------------------------------------------------------
    # Session Loading
    # ------------------------------------------------------------------

    def load_session(self, request: MixerSessionRequest, *, default_save_dir: str = "") -> None:
        """Stops active audio cleanly and decodes/aligns tracks in the isolated player subprocess."""
        pt = get_translations().preview
        self._load_seq += 1
        seq = self._load_seq
        self._active_title = request.title
        self._active_model = request.model_name
        self._default_save_dir = default_save_dir
        self._playing = False
        self._duration_sec = 0.0
        self._position_sec = 0.0
        self._loop_start_sec = None
        self._loop_end_sec = None
        self.loop_var.set(False)
        self._set_controls_enabled(False)
        self.header_var.set(f"{request.title} — {pt.loading_tracks}")
        self.atten_var.set("")
        self.clip_var.set("")
        self._clear_strips()

        master_gain = max(0.0, min(1.0, float(self.master_var.get()) / 100.0))
        level_match = bool(self.level_match_var.get())

        def _worker() -> None:
            try:
                if self.client.is_alive:
                    self.client.stop_playback()
                info = self.client.load_session(request)
                self.client.set_master_gain(master_gain)
                self.client.set_level_match(level_match)
                self._async_results.put(("loaded", seq, info))
            except Exception as exc:
                self._async_results.put(("load_err", seq, str(exc)))

        threading.Thread(target=_worker, name="mixer-load", daemon=True).start()

    def _apply_loaded_info(self, info: MixerLoadedInfo) -> None:
        pt = get_translations().preview
        self._duration_sec = info.duration_sec
        self._position_sec = 0.0
        self._waveform_peaks = info.waveform_peaks
        self._has_original = any(t.kind == "original" for t in info.tracks)
        self._ab_mode = "mix"

        sr_khz = f"{info.sample_rate / 1000.0:.1f}".rstrip("0").rstrip(".")
        self.header_var.set(f"{self._active_title}  •  {self._active_model}  •  {sr_khz} kHz")
        if abs(info.attenuation_factor - 1.0) > 1e-4:
            self.atten_var.set(pt.atten_fmt.format(factor=info.attenuation_factor))
        else:
            self.atten_var.set("")

        self._build_strips(info.tracks)
        self._set_controls_enabled(True)
        self._update_ab_button()
        self._update_time_label()
        self._redraw_waveform()

    def _clear_strips(self) -> None:
        for child in self.strips_frame.winfo_children():
            child.destroy()
        self._strips.clear()

    def _build_strips(self, tracks: tuple[TrackSource, ...]) -> None:
        self._clear_strips()
        pt = get_translations().preview
        mix_tracks = [t for t in tracks if t.kind != "original"]
        for col_idx, tr in enumerate(mix_tracks):
            card = ttk.Frame(self.strips_frame, padding=(6, 4))
            card.grid(row=col_idx // 4, column=col_idx % 4, sticky="ew", padx=3, pady=2)
            _ = self.strips_frame.columnconfigure(col_idx % 4, weight=1)

            top_line = ttk.Frame(card)
            top_line.pack(fill="x")
            ttk.Label(top_line, text=tr.label, font=("TkDefaultFont", 8, "bold")).pack(side="left")
            pct_var = tk.StringVar(value=f"{round(tr.gain * 100)}%")
            ttk.Label(top_line, textvariable=pct_var, font=("TkDefaultFont", 8), foreground=COLOR_TEXT_MUTED).pack(
                side="right"
            )

            ctl_line = ttk.Frame(card)
            ctl_line.pack(fill="x", pady=(2, 0))
            solo_var = tk.BooleanVar(value=tr.solo)
            mute_var = tk.BooleanVar(value=tr.mute)
            gain_var = tk.DoubleVar(value=tr.gain * 100.0)

            btn_s = ttk.Button(
                ctl_line,
                text=pt.solo_short,
                width=2,
                command=lambda tid=tr.track_id: self._toggle_solo(tid),
            )
            btn_s.pack(side="left", padx=(0, 2))
            btn_m = ttk.Button(
                ctl_line,
                text=pt.mute_short,
                width=2,
                command=lambda tid=tr.track_id: self._toggle_mute(tid),
            )
            btn_m.pack(side="left", padx=(0, 4))

            scale = ttk.Scale(
                ctl_line,
                from_=0.0,
                to=MAX_TRACK_GAIN * 100.0,
                variable=gain_var,
                command=lambda _v, tid=tr.track_id: self._on_strip_gain(tid),
            )
            scale.pack(side="left", fill="x", expand=True)
            _ = scale.bind("<Double-Button-1>", lambda _e, tid=tr.track_id: self._reset_strip_gain(tid))

            meter = ttk.Progressbar(card, mode="determinate", maximum=100, value=0)
            meter.pack(fill="x", pady=(2, 0))

            self._strips[tr.track_id] = _StripWidgets(
                track_id=tr.track_id,
                solo_var=solo_var,
                mute_var=mute_var,
                gain_var=gain_var,
                pct_var=pct_var,
                meter=meter,
                btn_solo=btn_s,
                btn_mute=btn_m,
            )
            self._refresh_strip_buttons(tr.track_id)

    def _refresh_strip_buttons(self, track_id: str) -> None:
        st = self._strips.get(track_id)
        if st is None:
            return
        pt = get_translations().preview
        _ = st.btn_solo.config(
            text=f"[{pt.solo_short}]" if st.solo_var.get() else pt.solo_short,
            style="Accent.TButton" if st.solo_var.get() else "TButton",
        )
        _ = st.btn_mute.config(
            text=f"[{pt.mute_short}]" if st.mute_var.get() else pt.mute_short,
            style="Red.TButton" if st.mute_var.get() else "TButton",
        )

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for btn in (self.btn_play, self.btn_stop, self.btn_save_mix, self.btn_loop_a, self.btn_loop_b, self.btn_loop_clr):
            _ = btn.config(state=state)
        _ = self.btn_ab.config(state="normal" if (enabled and self._has_original) else "disabled")

    # ------------------------------------------------------------------
    # Playback & Mixer Controls
    # ------------------------------------------------------------------

    def _dispatch(self, name: str, fn: Callable[[], object]) -> None:
        def _run() -> None:
            if self._closing or not self.client.is_alive:
                return
            with contextlib.suppress(Exception):
                _ = fn()

        threading.Thread(target=_run, daemon=True, name=name).start()

    def _toggle_play(self) -> None:
        if self._duration_sec <= 0.0:
            return
        target = not self._playing
        self._playing = target
        self._update_play_button()
        self._dispatch("mixer-play", self.client.play if target else self.client.pause)

    def _stop_playback(self) -> None:
        self._playing = False
        self._position_sec = self._loop_start_sec if (self.loop_var.get() and self._loop_start_sec is not None) else 0.0
        self._update_play_button()
        self._update_time_label()
        self._redraw_waveform()
        self._dispatch("mixer-stop", self.client.stop_playback)

    def _toggle_ab(self) -> None:
        if not self._has_original:
            return
        next_mode: AbMode = "original" if self._ab_mode == "mix" else "mix"
        self._ab_mode = next_mode
        self._update_ab_button()
        self._dispatch("mixer-ab", lambda: self.client.set_ab_mode(next_mode))

    def _update_ab_button(self) -> None:
        pt = get_translations().preview
        _ = self.btn_ab.config(
            text=pt.ab_original if self._ab_mode == "original" else pt.ab_mix,
            style="Accent.TButton" if self._ab_mode == "original" else "TButton",
        )

    def _update_play_button(self) -> None:
        pt = get_translations().preview
        _ = self.btn_play.config(text=f"⏸ {pt.btn_pause}" if self._playing else f"▶ {pt.btn_play}")

    def _on_level_match_changed(self) -> None:
        enabled = bool(self.level_match_var.get())
        if self._on_settings_changed is not None:
            self._on_settings_changed(self.master_var.get() / 100.0, enabled)
        self._dispatch("mixer-level", lambda: self.client.set_level_match(enabled))

    def _on_master_moved(self, _val: str) -> None:
        gain = max(0.0, min(1.0, self.master_var.get() / 100.0))
        if self._on_settings_changed is not None:
            self._on_settings_changed(gain, bool(self.level_match_var.get()))
        self._dispatch("mixer-master", lambda: self.client.set_master_gain(gain))

    def _toggle_solo(self, track_id: str) -> None:
        st = self._strips.get(track_id)
        if st is None:
            return
        new_val = not st.solo_var.get()
        st.solo_var.set(new_val)
        self._refresh_strip_buttons(track_id)
        self._dispatch("mixer-solo", lambda: self.client.set_track(track_id, solo=new_val))

    def _toggle_mute(self, track_id: str) -> None:
        st = self._strips.get(track_id)
        if st is None:
            return
        new_val = not st.mute_var.get()
        st.mute_var.set(new_val)
        self._refresh_strip_buttons(track_id)
        self._dispatch("mixer-mute", lambda: self.client.set_track(track_id, mute=new_val))

    def _on_strip_gain(self, track_id: str) -> None:
        st = self._strips.get(track_id)
        if st is None:
            return
        gain = max(0.0, min(MAX_TRACK_GAIN, st.gain_var.get() / 100.0))
        st.pct_var.set(f"{round(gain * 100)}%")
        self._dispatch("mixer-gain", lambda: self.client.set_track(track_id, gain=gain))

    def _reset_strip_gain(self, track_id: str) -> None:
        st = self._strips.get(track_id)
        if st is None:
            return
        st.gain_var.set(100.0)
        self._on_strip_gain(track_id)

    def _mark_loop_a(self) -> None:
        self._loop_start_sec = self._position_sec
        if self._loop_end_sec is not None and self._loop_end_sec <= self._loop_start_sec:
            self._loop_end_sec = self._duration_sec
        self.loop_var.set(True)
        self._on_loop_changed()

    def _mark_loop_b(self) -> None:
        self._loop_end_sec = max(self._position_sec, (self._loop_start_sec or 0.0) + 0.1)
        if self._loop_start_sec is None:
            self._loop_start_sec = 0.0
        self.loop_var.set(True)
        self._on_loop_changed()

    def _clear_loop(self) -> None:
        self._loop_start_sec = None
        self._loop_end_sec = None
        self.loop_var.set(False)
        self._on_loop_changed()

    def _on_loop_changed(self) -> None:
        enabled = bool(self.loop_var.get())
        s = self._loop_start_sec
        e = self._loop_end_sec
        self._redraw_waveform()
        self._dispatch("mixer-loop", lambda: self.client.set_loop(enabled, start_sec=s, end_sec=e))

    def _on_wave_seek(self, event: tk.Event[Any]) -> None:
        if self._duration_sec <= 0.0:
            return
        w = max(1, self.wave_canvas.winfo_width())
        frac = max(0.0, min(1.0, float(event.x) / float(w)))
        sec = frac * self._duration_sec
        self._position_sec = sec
        self._update_time_label()
        self._redraw_waveform()
        self._dispatch("mixer-seek", lambda: self.client.seek(sec))

    # ------------------------------------------------------------------
    # Waveform & Mix Export / Open Folder
    # ------------------------------------------------------------------

    def _redraw_waveform(self) -> None:
        c = self.wave_canvas
        c.delete("all")
        w = max(10, c.winfo_width())
        h = _WAVE_HEIGHT
        mid = h / 2.0

        if self.loop_var.get() and self._duration_sec > 0.0:
            s = (self._loop_start_sec or 0.0) / self._duration_sec * w
            e = ((self._loop_end_sec or self._duration_sec) / self._duration_sec) * w
            _ = c.create_rectangle(s, 0, max(s + 2, e), h, fill="#2d333b", outline="")

        peaks = self._waveform_peaks
        if peaks:
            n = len(peaks)
            step = float(w) / float(n)
            for idx, p in enumerate(peaks):
                x = idx * step + step * 0.5
                half = max(1.0, min(mid - 2.0, p * (mid - 3.0)))
                _ = c.create_line(x, mid - half, x, mid + half, fill=COLOR_ACCENT_BLUE, width=max(1, int(step)))

        if self._duration_sec > 0.0:
            cx = max(0.0, min(float(w), (self._position_sec / self._duration_sec) * w))
            _ = c.create_line(cx, 0, cx, h, fill=COLOR_STATUS_SUCCESS, width=2)

    def _update_time_label(self) -> None:
        self.time_var.set(f"{format_timecode(self._position_sec)} / {format_timecode(self._duration_sec)}")

    def _on_open_manifest(self) -> None:
        pt = get_translations().preview
        path = filedialog.askopenfilename(
            parent=self.winfo_toplevel(),
            title=pt.btn_open_folder,
            initialdir=self._default_save_dir or None,
            filetypes=[("Separation Manifest", "manifest.json"), ("JSON", "*.json")],
        )
        if not path:
            return
        try:
            req = build_session_from_manifest(Path(path))
        except Exception as exc:
            _ = messagebox.showerror(pt.err_title, str(exc), parent=self.winfo_toplevel())
            return
        self.load_session(req, default_save_dir=str(Path(path).parent))

    def _on_save_mix(self) -> None:
        pt = get_translations().preview
        if self._duration_sec <= 0.0 or not self.client.is_alive:
            return
        stem = Path(self._active_title).stem if self._active_title else "mix"
        out_path = filedialog.asksaveasfilename(
            parent=self.winfo_toplevel(),
            title=pt.save_mix_title,
            initialdir=self._default_save_dir or None,
            initialfile=f"{stem}__custom_mix.wav",
            defaultextension=".wav",
            filetypes=[("WAV 24-bit", "*.wav"), ("FLAC", "*.flac"), ("MP3 320k", "*.mp3")],
        )
        if not out_path:
            return
        target = Path(out_path)
        suf = target.suffix.lower()
        fmt = (
            AudioExportFormat.FLAC
            if suf == ".flac"
            else AudioExportFormat.MP3_320
            if suf == ".mp3"
            else AudioExportFormat.WAV_24
        )
        _ = self.btn_save_mix.config(state="disabled")
        seq = self._load_seq

        def _work() -> None:
            try:
                _ = self.client.export_mix(target, fmt)
                self._async_results.put(("exported", seq, str(target)))
            except Exception as exc:
                self._async_results.put(("export_err", seq, str(exc)))

        threading.Thread(target=_work, name="mixer-export", daemon=True).start()

    # ------------------------------------------------------------------
    # Event Polling & Lifecycle
    # ------------------------------------------------------------------

    def poll_player_events(self) -> None:
        if self._closing:
            return
        pt = get_translations().preview
        while True:
            try:
                kind, seq, payload = self._async_results.get_nowait()
            except queue.Empty:
                break
            if kind == "loaded" and seq == self._load_seq and isinstance(payload, MixerLoadedInfo):
                self._apply_loaded_info(payload)
            elif kind == "load_err" and seq == self._load_seq:
                self.header_var.set(pt.no_session)
                _ = messagebox.showerror(pt.err_title, str(payload), parent=self.winfo_toplevel())
            elif kind == "exported":
                if self._duration_sec > 0.0:
                    _ = self.btn_save_mix.config(state="normal")
                _ = messagebox.showinfo(pt.save_mix_title, pt.save_mix_done_fmt.format(path=str(payload)), parent=self.winfo_toplevel())
            elif kind == "export_err":
                if self._duration_sec > 0.0:
                    _ = self.btn_save_mix.config(state="normal")
                _ = messagebox.showerror(pt.err_title, str(payload), parent=self.winfo_toplevel())

        while True:
            try:
                ev = self.client.events.get_nowait()
            except queue.Empty:
                break
            if ev.kind == "ended":
                self._playing = False
                self._position_sec = self._duration_sec
                self._update_play_button()
                self._update_time_label()
                self._redraw_waveform()
            elif ev.kind == "telemetry" and ev.telemetry is not None:
                self._apply_telemetry(ev.telemetry)

    def _apply_telemetry(self, tel: PlayerTelemetry) -> None:
        pt = get_translations().preview
        self._position_sec = tel.position_sec
        self._playing = tel.playing
        self._ab_mode = tel.ab_mode
        self._update_play_button()
        self._update_ab_button()
        self._update_time_label()
        self._redraw_waveform()
        self.clip_var.set(pt.clip_warn if tel.clipped else "")
        for tid, st in self._strips.items():
            peak = tel.track_peaks.get(tid, 0.0)
            st.meter["value"] = max(0, min(100, int(peak * 100)))

    def refresh_translations(self) -> None:
        pt = get_translations().preview
        _ = self.config(text=pt.frame_title)
        _ = self.btn_open_folder.config(text=pt.btn_open_folder)
        _ = self.btn_save_mix.config(text=pt.btn_save_mix)
        _ = self.btn_stop.config(text=f"⏹ {pt.btn_stop}")
        _ = self.chk_level_match.config(text=pt.level_match)
        _ = self.chk_loop.config(text=pt.loop_ab)
        _ = self.btn_loop_a.config(text=pt.loop_set_a)
        _ = self.btn_loop_b.config(text=pt.loop_set_b)
        _ = self.btn_loop_clr.config(text=pt.loop_clear)
        _ = self.lbl_master.config(text=pt.master_vol)
        self._update_play_button()
        self._update_ab_button()
        for tid in self._strips:
            self._refresh_strip_buttons(tid)

    def _request_close(self) -> None:
        if self._playing:
            self._stop_playback()
        if self._on_close_requested is not None:
            self._on_close_requested()

    def shutdown(self) -> None:
        self._closing = True
        self.client.stop()
