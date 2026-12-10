"""Persistent benchmark results kept outside ModelSpec (they are host-specific and must not touch spec_digest)."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import cast, final

from app.core.logging import get_logger
from app.models.contracts import BenchmarkRecord

logger = get_logger(__name__)

BENCHMARK_STORE_VERSION = 1
MAX_STORED_RECORDS = 500


@final
class BenchmarkStore:
    """Tolerant JSON store: unreadable files or invalid records are skipped, never fatal."""

    def __init__(self, path: Path) -> None:
        self.path: Path = path
        self._lock: threading.Lock = threading.Lock()
        self._records: list[BenchmarkRecord] = self._load()

    def _load(self) -> list[BenchmarkRecord]:
        if not self.path.is_file():
            return []
        try:
            raw: object = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable benchmark store %s: %s", self.path, exc)
            return []
        if not isinstance(raw, dict):
            return []
        items = cast(dict[str, object], raw).get("records")
        if not isinstance(items, list):
            return []
        out: list[BenchmarkRecord] = []
        for item in cast(list[object], items):
            try:
                out.append(BenchmarkRecord.from_dict(item))
            except Exception as exc:
                logger.warning("Skipping invalid benchmark record: %s", exc)
        return out[-MAX_STORED_RECORDS:]

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": BENCHMARK_STORE_VERSION, "records": [r.to_dict() for r in self._records]}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        _ = tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, record: BenchmarkRecord) -> None:
        with self._lock:
            self._records.append(record)
            self._records = self._records[-MAX_STORED_RECORDS:]
            self._save_locked()

    def records(self, model_id: str | None = None) -> list[BenchmarkRecord]:
        with self._lock:
            return [r for r in self._records if model_id is None or r.model_id == model_id]

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._save_locked()

    def measured_vram_gb(
        self,
        model_id: str,
        *,
        spec_digest: str | None = None,
        gpu_name: str | None = None,
    ) -> float | None:
        """Highest observed reserved (else allocated) VRAM for this model on a CUDA device.

        Records for another spec_digest (model changed) or another GPU are ignored when those are known.
        """
        best: float | None = None
        for rec in self.records(model_id):
            if not rec.device.startswith("cuda"):
                continue
            if spec_digest is not None and rec.spec_digest is not None and rec.spec_digest != spec_digest:
                continue
            if gpu_name is not None and rec.gpu_name is not None and rec.gpu_name != gpu_name:
                continue
            value = rec.peak_vram_reserved_gb if rec.peak_vram_reserved_gb is not None else rec.peak_vram_gb
            if value <= 0.0:
                continue
            best = value if best is None else max(best, value)
        return best
