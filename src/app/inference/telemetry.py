"""Worker-side runtime measurements: wall time, CUDA peak memory, process peak RAM, device identity.

Everything is best effort: a missing probe yields None instead of failing the job.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
import time
from typing import Any

from app.inference.contracts import RuntimeTelemetry

_GB = float(1024**3)


def _torch() -> Any | None:
    try:
        import torch
    except Exception:
        return None
    return torch


def _cuda_index(device: str) -> int | None:
    if not device.startswith("cuda"):
        return None
    _, _, idx = device.partition(":")
    return int(idx) if idx.isdigit() else 0


def process_peak_ram_gb() -> float | None:
    """Peak resident memory of this process (Windows PeakWorkingSetSize / POSIX ru_maxrss)."""
    try:
        if sys.platform == "win32":

            class _Counters(ctypes.Structure):
                _fields_ = [  # pyright: ignore[reportUnannotatedClassAttribute]
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _Counters()
            counters.cb = ctypes.sizeof(_Counters)
            windll: Any = getattr(ctypes, "windll")
            kernel32 = windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            get_info = kernel32.K32GetProcessMemoryInfo
            get_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            get_info.restype = ctypes.c_int
            handle = kernel32.GetCurrentProcess()
            if not get_info(handle, ctypes.byref(counters), counters.cb):
                return None
            return float(counters.PeakWorkingSetSize) / _GB
        import resource

        peak_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes, Linux kilobytes.
        return (peak_kb if sys.platform == "darwin" else peak_kb * 1024.0) / _GB
    except Exception:
        return None


def device_identity(device: str) -> tuple[str | None, str | None, str | None]:
    """(gpu_name, driver_version, torch_version)."""
    torch = _torch()
    if torch is None:
        return None, None, None
    torch_version = str(getattr(torch, "__version__", "")) or None
    gpu_name: str | None = None
    driver: str | None = None
    idx = _cuda_index(device)
    if idx is not None:
        with contextlib.suppress(Exception):
            gpu_name = str(torch.cuda.get_device_name(idx))
        driver = _nvml_driver_version()
    return gpu_name, driver, torch_version


def _nvml_driver_version() -> str | None:
    """Optional: only when pynvml is installed (not a hard dependency)."""
    try:
        import pynvml  # pyright: ignore[reportMissingImports]
    except Exception:
        return None
    try:
        nvml: Any = pynvml
        nvml.nvmlInit()
        try:
            ver = nvml.nvmlSystemGetDriverVersion()
            return ver.decode() if isinstance(ver, bytes) else str(ver)
        finally:
            nvml.nvmlShutdown()
    except Exception:
        return None


class TelemetryProbe:
    """Measures one load or inference: call start() before and finish() after the measured work."""

    def __init__(self, device: str) -> None:
        self.device: str = device
        self._t0: float = 0.0
        self._cuda_idx: int | None = _cuda_index(device)

    def start(self) -> None:
        torch = _torch()
        if torch is not None and self._cuda_idx is not None:
            with contextlib.suppress(Exception):
                torch.cuda.synchronize(self._cuda_idx)
                torch.cuda.reset_peak_memory_stats(self._cuda_idx)
        self._t0 = time.perf_counter()

    def _elapsed(self) -> float:
        torch = _torch()
        if torch is not None and self._cuda_idx is not None:
            with contextlib.suppress(Exception):
                torch.cuda.synchronize(self._cuda_idx)
        return max(0.0, time.perf_counter() - self._t0)

    def _cuda_peaks(self) -> tuple[float | None, float | None]:
        torch = _torch()
        if torch is None or self._cuda_idx is None:
            return None, None
        try:
            alloc = float(torch.cuda.max_memory_allocated(self._cuda_idx)) / _GB
            reserved = float(torch.cuda.max_memory_reserved(self._cuda_idx)) / _GB
        except Exception:
            return None, None
        return alloc, reserved

    def finish_load(self) -> RuntimeTelemetry:
        elapsed = self._elapsed()
        gpu, driver, torch_ver = device_identity(self.device)
        return RuntimeTelemetry(load_time_sec=elapsed, gpu_name=gpu, driver_version=driver, torch_version=torch_ver)

    def finish_infer(self) -> RuntimeTelemetry:
        elapsed = self._elapsed()
        alloc, reserved = self._cuda_peaks()
        gpu, driver, torch_ver = device_identity(self.device)
        return RuntimeTelemetry(
            processing_time_sec=elapsed,
            peak_vram_allocated_gb=alloc,
            peak_vram_reserved_gb=reserved,
            peak_ram_gb=process_peak_ram_gb(),
            gpu_name=gpu,
            driver_version=driver,
            torch_version=torch_ver,
        )
