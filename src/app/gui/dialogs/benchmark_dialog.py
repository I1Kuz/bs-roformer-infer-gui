"""Benchmark dialog: runs selected models on one test file through the regular queue and shows telemetry."""

from __future__ import annotations

import queue
import shutil
import tempfile
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import final

from app.audio.scanner import SUPPORTED_AUDIO_PATTERNS
from app.core.i18n import get_translations
from app.gui.styles import COLOR_BG_DARK, COLOR_TEXT_MUTED
from app.gui.utils import apply_dark_titlebar
from app.inference.benchmark_runner import BenchmarkOutcome, BenchmarkQueue, BenchmarkRunner, BenchmarkTask
from app.models.benchmarks import BenchmarkStore

_COLUMNS = ("device", "time", "rtf", "vram", "ram", "load", "status")


def format_outcome_row(outcome: BenchmarkOutcome) -> tuple[str, ...]:
    """Values for the result table (model name is the tree text)."""
    rec = outcome.record
    if rec is None:
        return ("", "", "", "", "", "", outcome.error or "")

    def num(v: float | None, digits: int = 2) -> str:
        return "" if v is None else f"{v:.{digits}f}"

    rtf = rec.duration_sec / rec.processing_time_sec if rec.processing_time_sec > 0 else None
    vram = rec.peak_vram_reserved_gb if rec.peak_vram_reserved_gb is not None else rec.peak_vram_gb
    return (
        f"{rec.device} / {rec.precision}",
        num(rec.processing_time_sec),
        num(rtf, 1),
        num(vram) if rec.device.startswith("cuda") else "",
        num(rec.peak_ram_gb),
        num(rec.load_time_sec),
        get_translations().model_dialog.bench_ok,
    )


@final
class BenchmarkDialog(tk.Toplevel):
    def __init__(
        self,
        parent: tk.Misc,
        *,
        tasks: list[BenchmarkTask],
        queue_manager: BenchmarkQueue,
        store: BenchmarkStore,
        is_queue_busy: Callable[[], bool],
        on_finished: Callable[[], None] | None = None,
        on_open_in_mixer: Callable[[Path, Path | None], None] | None = None,
        initial_dir: str = "",
    ) -> None:
        super().__init__(parent)
        mt = get_translations().model_dialog
        self.title(mt.bench_title)
        self.transient(parent.winfo_toplevel())
        apply_dark_titlebar(self)
        _ = self.configure(bg=COLOR_BG_DARK)
        self.geometry("860x420")

        self.tasks: list[BenchmarkTask] = tasks
        self._queue_manager: BenchmarkQueue = queue_manager
        self._store: BenchmarkStore = store
        self._is_queue_busy: Callable[[], bool] = is_queue_busy
        self._on_finished: Callable[[], None] | None = on_finished
        self._on_open_in_mixer: Callable[[Path, Path | None], None] | None = on_open_in_mixer
        self._initial_dir: str = initial_dir
        self._events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._runner: BenchmarkRunner | None = None
        self._thread: threading.Thread | None = None
        self._work_dir: Path | None = None
        self._outcomes: dict[str, BenchmarkOutcome] = {}

        frame = ttk.Frame(self, padding=10)
        frame.pack(fill="both", expand=True)

        top = ttk.Frame(frame)
        top.pack(fill="x")
        ttk.Label(top, text=mt.bench_input_label).pack(side="left")
        self.input_var: tk.StringVar = tk.StringVar(value="")
        ttk.Entry(top, textvariable=self.input_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(top, text=mt.bench_browse, command=self._browse).pack(side="left")

        opts = ttk.Frame(frame)
        opts.pack(fill="x", pady=(6, 0))
        self.warmup_var: tk.BooleanVar = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text=mt.bench_warmup, variable=self.warmup_var).pack(side="left")
        self.keep_outputs_var: tk.BooleanVar = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text=mt.bench_keep_outputs, variable=self.keep_outputs_var).pack(
            side="left", padx=(14, 0)
        )
        ttk.Label(frame, text=mt.bench_note, foreground=COLOR_TEXT_MUTED, wraplength=820).pack(anchor="w", pady=(4, 6))

        self.tree: ttk.Treeview = ttk.Treeview(frame, columns=_COLUMNS, height=8)
        headings = {
            "#0": mt.bench_col_model,
            "device": mt.bench_col_device,
            "time": mt.bench_col_time,
            "rtf": mt.bench_col_rtf,
            "vram": mt.bench_col_vram,
            "ram": mt.bench_col_ram,
            "load": mt.bench_col_load,
            "status": mt.bench_col_status,
        }
        for col, text in headings.items():
            _ = self.tree.heading(col, text=text)
        _ = self.tree.column("#0", width=220)
        for col in _COLUMNS:
            _ = self.tree.column(col, width=150 if col in ("device", "status") else 80, anchor="w")
        self.tree.pack(fill="both", expand=True)
        for task in tasks:
            _ = self.tree.insert("", "end", iid=task.spec.id, text=task.spec.name, values=("",) * len(_COLUMNS))

        bottom = ttk.Frame(frame)
        bottom.pack(fill="x", pady=(8, 0))
        self.status_var: tk.StringVar = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self.status_var).pack(side="left")
        ttk.Button(bottom, text=mt.bench_close, command=self._close).pack(side="right")
        self.btn_cancel: ttk.Button = ttk.Button(bottom, text=mt.bench_cancel, command=self._cancel, state="disabled")
        self.btn_cancel.pack(side="right", padx=6)
        self.btn_run: ttk.Button = ttk.Button(bottom, text=mt.bench_run, command=self._run)
        self.btn_run.pack(side="right")
        self.btn_open_mixer: ttk.Button = ttk.Button(
            bottom, text=mt.bench_open_mixer, command=self._open_selected_in_mixer, state="disabled"
        )
        if on_open_in_mixer is not None:
            self.btn_open_mixer.pack(side="right", padx=(0, 6))

        _ = self.tree.bind("<<TreeviewSelect>>", lambda _e: self._update_mixer_btn())
        self.protocol("WM_DELETE_WINDOW", self._close)
        _ = self.after(100, self._poll)

    def _browse(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            initialdir=self._initial_dir or None,
            filetypes=[("Audio", " ".join(SUPPORTED_AUDIO_PATTERNS)), ("All", "*.*")],
        )
        if path:
            self.input_var.set(path)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        mt = get_translations().model_dialog
        if self.running:
            return
        path = Path(self.input_var.get().strip())
        if not path.is_file():
            _ = messagebox.showwarning(mt.bench_title, mt.bench_need_input, parent=self)
            return
        if self._is_queue_busy():
            _ = messagebox.showwarning(mt.bench_title, mt.bench_queue_busy, parent=self)
            return
        for task in self.tasks:
            self.tree.item(task.spec.id, values=("",) * len(_COLUMNS))
        self._outcomes.clear()
        self._cleanup_work_dir()
        keep = bool(self.keep_outputs_var.get())
        work_dir = Path(tempfile.mkdtemp(prefix="bsr-bench-")) if keep else None
        self._work_dir = work_dir
        runner = BenchmarkRunner(
            self._queue_manager,
            self._store,
            input_file=path,
            warmup=bool(self.warmup_var.get()),
            work_dir=work_dir,
            keep_outputs=keep,
            on_status=lambda i, n, name, stage: self._events.put(("status", (i, n, name, stage))),
        )
        self._runner = runner
        _ = self.btn_open_mixer.config(state="disabled")

        def _work() -> None:
            try:
                results = runner.run(self.tasks)
            except Exception as exc:
                self._events.put(("error", str(exc)))
                results = []
            self._events.put(("done", results))

        self._thread = threading.Thread(target=_work, daemon=True, name="benchmark")
        _ = self.btn_run.config(state="disabled")
        _ = self.btn_cancel.config(state="normal")
        self._thread.start()

    def _cancel(self) -> None:
        if self._runner is not None:
            self._runner.cancel()

    def _poll(self) -> None:
        mt = get_translations().model_dialog
        try:
            while True:
                kind, payload = self._events.get_nowait()
                if kind == "status" and isinstance(payload, tuple):
                    idx, total, name, stage = payload  # pyright: ignore[reportUnknownVariableType]
                    stage_text = mt.bench_stage_warmup if stage == "warmup" else mt.bench_stage_measure
                    self.status_var.set(
                        mt.bench_status_fmt.format(idx=int(idx) + 1, total=total, model=name, stage=stage_text)  # pyright: ignore[reportUnknownArgumentType]
                    )
                elif kind == "error":
                    self.status_var.set(str(payload))
                elif kind == "done" and isinstance(payload, list):
                    for outcome in payload:  # pyright: ignore[reportUnknownVariableType]
                        if isinstance(outcome, BenchmarkOutcome) and self.tree.exists(outcome.model_id):
                            self.tree.item(outcome.model_id, values=format_outcome_row(outcome))
                            self._outcomes[outcome.model_id] = outcome
                    cancelled = self._runner is not None and self._runner.cancelled
                    self.status_var.set(mt.bench_cancelled if cancelled else mt.bench_done)
                    _ = self.btn_run.config(state="normal")
                    _ = self.btn_cancel.config(state="disabled")
                    self._update_mixer_btn()
                    if self._on_finished is not None:
                        self._on_finished()
        except queue.Empty:
            pass
        if self.winfo_exists():
            _ = self.after(150, self._poll)

    def _update_mixer_btn(self) -> None:
        if self._on_open_in_mixer is None:
            return
        sel = self.tree.selection()
        out = self._outcomes.get(sel[0]) if sel else None
        ok = out is not None and out.manifest_path is not None and Path(out.manifest_path).is_file()
        _ = self.btn_open_mixer.config(state="normal" if ok else "disabled")

    def _open_selected_in_mixer(self) -> None:
        if self._on_open_in_mixer is None:
            return
        sel = self.tree.selection()
        if not sel:
            return
        out = self._outcomes.get(sel[0])
        if out is None or out.manifest_path is None:
            return
        orig = Path(out.input_file) if out.input_file else None
        self._on_open_in_mixer(Path(out.manifest_path), orig)

    def _cleanup_work_dir(self) -> None:
        if self._work_dir is not None and self._work_dir.exists():
            shutil.rmtree(self._work_dir, ignore_errors=True)
        self._work_dir = None

    def _close(self) -> None:
        if self._runner is not None and self.running:
            self._runner.cancel()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._cleanup_work_dir()
        self.destroy()
