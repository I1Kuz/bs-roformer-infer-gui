from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, final


class ChildProcessHandle(Protocol):
    """Unified handle for a managed child process with optional OS process-tree job containment."""

    pid: int
    stdin: io.TextIOWrapper | None
    stdout: io.TextIOWrapper | None
    stderr: io.TextIOWrapper | None

    def poll(self) -> int | None: ...
    def wait(self, timeout: float | None = None) -> int: ...
    def kill_tree(self) -> None: ...
    def close(self) -> None: ...


if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes as wt
    import msvcrt

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _CREATE_SUSPENDED = 0x00000004
    _CREATE_NO_WINDOW = 0x08000000
    _EXTENDED_STARTUPINFO_PRESENT = 0x00080000
    _STARTF_USESTDHANDLES = 0x00000100
    _HANDLE_FLAG_INHERIT = 0x00000001
    _PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
    _JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _WAIT_OBJECT_0 = 0x00000000
    _WAIT_TIMEOUT = 0x00000102
    _STILL_ACTIVE = 259
    _INFINITE = 0xFFFFFFFF

    @final
    class _STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wt.DWORD),
            ("lpReserved", wt.LPWSTR),
            ("lpDesktop", wt.LPWSTR),
            ("lpTitle", wt.LPWSTR),
            ("dwX", wt.DWORD),
            ("dwY", wt.DWORD),
            ("dwXSize", wt.DWORD),
            ("dwYSize", wt.DWORD),
            ("dwXCountChars", wt.DWORD),
            ("dwYCountChars", wt.DWORD),
            ("dwFillAttribute", wt.DWORD),
            ("dwFlags", wt.DWORD),
            ("wShowWindow", wt.WORD),
            ("cbReserved2", wt.WORD),
            ("lpReserved2", ctypes.POINTER(wt.BYTE)),
            ("hStdInput", wt.HANDLE),
            ("hStdOutput", wt.HANDLE),
            ("hStdError", wt.HANDLE),
        ]

    @final
    class _STARTUPINFOEXW(ctypes.Structure):
        _fields_ = [
            ("StartupInfo", _STARTUPINFOW),
            ("lpAttributeList", wt.LPVOID),
        ]

    @final
    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wt.HANDLE),
            ("hThread", wt.HANDLE),
            ("dwProcessId", wt.DWORD),
            ("dwThreadId", wt.DWORD),
        ]

    @final
    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wt.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wt.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wt.DWORD),
            ("SchedulingClass", wt.DWORD),
        ]

    @final
    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    @final
    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _kernel32.CreateJobObjectW.argtypes = [wt.LPVOID, wt.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wt.HANDLE

    _kernel32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD]
    _kernel32.SetInformationJobObject.restype = wt.BOOL

    _kernel32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wt.BOOL

    _kernel32.TerminateJobObject.argtypes = [wt.HANDLE, wt.UINT]
    _kernel32.TerminateJobObject.restype = wt.BOOL

    _kernel32.ResumeThread.argtypes = [wt.HANDLE]
    _kernel32.ResumeThread.restype = wt.DWORD

    _kernel32.SetHandleInformation.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD]
    _kernel32.SetHandleInformation.restype = wt.BOOL

    _kernel32.InitializeProcThreadAttributeList.argtypes = [
        wt.LPVOID,
        wt.DWORD,
        wt.DWORD,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _kernel32.InitializeProcThreadAttributeList.restype = wt.BOOL

    _kernel32.UpdateProcThreadAttribute.argtypes = [
        wt.LPVOID,
        wt.DWORD,
        ctypes.c_size_t,
        wt.LPVOID,
        ctypes.c_size_t,
        wt.LPVOID,
        wt.LPVOID,
    ]
    _kernel32.UpdateProcThreadAttribute.restype = wt.BOOL

    _kernel32.DeleteProcThreadAttributeList.argtypes = [wt.LPVOID]
    _kernel32.DeleteProcThreadAttributeList.restype = None

    _kernel32.CreateProcessW.argtypes = [
        wt.LPCWSTR,
        wt.LPWSTR,
        wt.LPVOID,
        wt.LPVOID,
        wt.BOOL,
        wt.DWORD,
        wt.LPCWSTR,
        wt.LPCWSTR,
        wt.LPVOID,
        ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    _kernel32.CreateProcessW.restype = wt.BOOL

    _kernel32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    _kernel32.WaitForSingleObject.restype = wt.DWORD

    _kernel32.GetExitCodeProcess.argtypes = [wt.HANDLE, ctypes.POINTER(wt.DWORD)]
    _kernel32.GetExitCodeProcess.restype = wt.BOOL

    _kernel32.TerminateProcess.argtypes = [wt.HANDLE, wt.UINT]
    _kernel32.TerminateProcess.restype = wt.BOOL

    _kernel32.CloseHandle.argtypes = [wt.HANDLE]
    _kernel32.CloseHandle.restype = wt.BOOL

    def _build_windows_env_block(env: Mapping[str, str]) -> ctypes.Array[ctypes.c_wchar]:
        items = [f"{k}={v}" for k, v in sorted(env.items(), key=lambda kv: kv[0].upper()) if "\x00" not in k and "\x00" not in v]
        block = "\x00".join(items) + "\x00\x00"
        return ctypes.create_unicode_buffer(block)

    @final
    class Win32JobChildProcess:
        """Windows child process bound to a KILL_ON_JOB_CLOSE Job Object before ResumeThread."""

        def __init__(
            self,
            *,
            pid: int,
            h_process: int,
            h_job: int,
            stdin: io.TextIOWrapper,
            stdout: io.TextIOWrapper,
            stderr: io.TextIOWrapper,
        ) -> None:
            self.pid: int = pid
            self._h_process: int | None = h_process
            self._h_job: int | None = h_job
            self.stdin: io.TextIOWrapper | None = stdin
            self.stdout: io.TextIOWrapper | None = stdout
            self.stderr: io.TextIOWrapper | None = stderr
            self._returncode: int | None = None

        def poll(self) -> int | None:
            if self._returncode is not None:
                return self._returncode
            if self._h_process is None:
                return None
            wait_res = _kernel32.WaitForSingleObject(wt.HANDLE(self._h_process), 0)
            if wait_res != _WAIT_OBJECT_0:
                return None
            code = wt.DWORD(0)
            if _kernel32.GetExitCodeProcess(wt.HANDLE(self._h_process), ctypes.byref(code)):
                self._returncode = int(code.value)
            else:
                self._returncode = -1
            return self._returncode

        def wait(self, timeout: float | None = None) -> int:
            if self._returncode is not None:
                return self._returncode
            if self._h_process is None:
                return -1

            if timeout is None:
                _ = _kernel32.WaitForSingleObject(wt.HANDLE(self._h_process), _INFINITE)
            else:
                ms = max(0, int(timeout * 1000))
                wait_res = _kernel32.WaitForSingleObject(wt.HANDLE(self._h_process), wt.DWORD(ms))
                if wait_res == _WAIT_TIMEOUT:
                    raise subprocess.TimeoutExpired(cmd="worker", timeout=timeout)

            code = wt.DWORD(0)
            if _kernel32.GetExitCodeProcess(wt.HANDLE(self._h_process), ctypes.byref(code)):
                val = int(code.value)
                # Poll briefly if STILL_ACTIVE raced right as handle signaled
                if val == _STILL_ACTIVE:
                    time.sleep(0.01)
                    _ = _kernel32.GetExitCodeProcess(wt.HANDLE(self._h_process), ctypes.byref(code))
                    val = int(code.value)
                self._returncode = val
            else:
                self._returncode = -1
            return self._returncode

        def kill_tree(self) -> None:
            if self._h_job is not None:
                _ = _kernel32.TerminateJobObject(wt.HANDLE(self._h_job), 1)
                _ = _kernel32.CloseHandle(wt.HANDLE(self._h_job))
                self._h_job = None
            elif self._h_process is not None and self.poll() is None:
                _ = _kernel32.TerminateProcess(wt.HANDLE(self._h_process), 1)

        def close(self) -> None:
            self.kill_tree()
            for stream_name in ("stdin", "stdout", "stderr"):
                stream: io.TextIOWrapper | None = getattr(self, stream_name)
                if stream is not None:
                    with contextlib.suppress(Exception):
                        stream.close()
                    setattr(self, stream_name, None)
            if self._h_process is not None:
                _ = _kernel32.CloseHandle(wt.HANDLE(self._h_process))
                self._h_process = None

    def _win32_raise(msg: str) -> OSError:
        err = ctypes.get_last_error()
        return ctypes.WinError(err) if err else OSError(msg)

    def spawn_contained_child(
        args: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
    ) -> ChildProcessHandle:
        """Spawns a child suspended, assigns it to a KILL_ON_JOB_CLOSE Job Object, then resumes it."""
        cmd_line = subprocess.list2cmdline(list(args))

        p2c_read, p2c_write = os.pipe()
        c2p_read, c2p_write = os.pipe()
        err_read, err_write = os.pipe()

        child_fds = (p2c_read, c2p_write, err_write)
        parent_fds = (p2c_write, c2p_read, err_read)
        child_handles_closed = False
        parent_fds_wrapped = False

        h_job = _kernel32.CreateJobObjectW(None, None)
        if not h_job:
            for fd in (*child_fds, *parent_fds):
                with contextlib.suppress(OSError):
                    os.close(fd)
            raise _win32_raise("CreateJobObjectW failed")

        attr_buf: ctypes.Array[ctypes.c_byte] | None = None
        attr_initialized = False
        pi = _PROCESS_INFORMATION()

        try:
            limit_info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            limit_info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not _kernel32.SetInformationJobObject(
                h_job,
                _JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS,
                ctypes.byref(limit_info),
                ctypes.sizeof(limit_info),
            ):
                raise _win32_raise("SetInformationJobObject failed")

            h_stdin_r = msvcrt.get_osfhandle(p2c_read)
            h_stdout_w = msvcrt.get_osfhandle(c2p_write)
            h_stderr_w = msvcrt.get_osfhandle(err_write)

            for h in (h_stdin_r, h_stdout_w, h_stderr_w):
                if not _kernel32.SetHandleInformation(wt.HANDLE(h), _HANDLE_FLAG_INHERIT, _HANDLE_FLAG_INHERIT):
                    raise _win32_raise("SetHandleInformation failed")

            handle_array = (wt.HANDLE * 3)(wt.HANDLE(h_stdin_r), wt.HANDLE(h_stdout_w), wt.HANDLE(h_stderr_w))

            attr_size = ctypes.c_size_t(0)
            _ = _kernel32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(attr_size))
            attr_buf = (ctypes.c_byte * attr_size.value)()
            if not _kernel32.InitializeProcThreadAttributeList(
                ctypes.cast(attr_buf, wt.LPVOID),
                1,
                0,
                ctypes.byref(attr_size),
            ):
                raise _win32_raise("InitializeProcThreadAttributeList failed")
            attr_initialized = True

            if not _kernel32.UpdateProcThreadAttribute(
                ctypes.cast(attr_buf, wt.LPVOID),
                0,
                _PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                ctypes.cast(handle_array, wt.LPVOID),
                ctypes.sizeof(handle_array),
                None,
                None,
            ):
                raise _win32_raise("UpdateProcThreadAttribute failed")

            si = _STARTUPINFOEXW()
            si.StartupInfo.cb = ctypes.sizeof(_STARTUPINFOEXW)
            si.StartupInfo.dwFlags = _STARTF_USESTDHANDLES
            si.StartupInfo.hStdInput = wt.HANDLE(h_stdin_r)
            si.StartupInfo.hStdOutput = wt.HANDLE(h_stdout_w)
            si.StartupInfo.hStdError = wt.HANDLE(h_stderr_w)
            si.lpAttributeList = ctypes.cast(attr_buf, wt.LPVOID)

            env_block = _build_windows_env_block(env)
            flags = (
                _CREATE_SUSPENDED
                | _CREATE_NO_WINDOW
                | _EXTENDED_STARTUPINFO_PRESENT
                | 0x00000400  # CREATE_UNICODE_ENVIRONMENT
            )

            cmd_buf = ctypes.create_unicode_buffer(cmd_line)
            if not _kernel32.CreateProcessW(
                None,
                cmd_buf,
                None,
                None,
                True,
                flags,
                ctypes.cast(env_block, wt.LPCWSTR),
                str(cwd),
                ctypes.byref(si),
                ctypes.byref(pi),
            ):
                raise _win32_raise("CreateProcessW failed")

            # Child owns inherited ends; close parent copies of child handles immediately
            for fd in child_fds:
                with contextlib.suppress(OSError):
                    os.close(fd)
            child_handles_closed = True

            if not _kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
                err = _win32_raise("AssignProcessToJobObject failed")
                _ = _kernel32.TerminateProcess(pi.hProcess, 1)
                raise err

            if _kernel32.ResumeThread(pi.hThread) == 0xFFFFFFFF:
                err = _win32_raise("ResumeThread failed")
                _ = _kernel32.TerminateJobObject(h_job, 1)
                raise err

            _ = _kernel32.CloseHandle(pi.hThread)
            pi.hThread = None

            stdin_wrap = os.fdopen(p2c_write, "w", encoding="utf-8", buffering=1)
            stdout_wrap = os.fdopen(c2p_read, "r", encoding="utf-8", buffering=1)
            stderr_wrap = os.fdopen(err_read, "r", encoding="utf-8", buffering=1)
            parent_fds_wrapped = True

            return Win32JobChildProcess(
                pid=int(pi.dwProcessId),
                h_process=int(pi.hProcess),
                h_job=int(h_job),
                stdin=stdin_wrap,
                stdout=stdout_wrap,
                stderr=stderr_wrap,
            )
        except Exception:
            if not child_handles_closed:
                for fd in child_fds:
                    with contextlib.suppress(OSError):
                        os.close(fd)
            if not parent_fds_wrapped:
                for fd in parent_fds:
                    with contextlib.suppress(OSError):
                        os.close(fd)
            if pi.hThread:
                _ = _kernel32.CloseHandle(pi.hThread)
            if pi.hProcess:
                with contextlib.suppress(Exception):
                    _ = _kernel32.TerminateProcess(pi.hProcess, 1)
                _ = _kernel32.CloseHandle(pi.hProcess)
            if h_job:
                _ = _kernel32.CloseHandle(h_job)
            raise
        finally:
            if attr_initialized and attr_buf is not None:
                _kernel32.DeleteProcThreadAttributeList(ctypes.cast(attr_buf, wt.LPVOID))

else:

    @final
    class PosixChildProcess:
        """POSIX fallback wrapper around subprocess.Popen."""

        def __init__(self, proc: subprocess.Popen[str]) -> None:
            self._proc: subprocess.Popen[str] = proc
            self.pid: int = proc.pid
            self.stdin: io.TextIOWrapper | None = proc.stdin  # type: ignore[assignment]
            self.stdout: io.TextIOWrapper | None = proc.stdout  # type: ignore[assignment]
            self.stderr: io.TextIOWrapper | None = proc.stderr  # type: ignore[assignment]

        def poll(self) -> int | None:
            return self._proc.poll()

        def wait(self, timeout: float | None = None) -> int:
            return self._proc.wait(timeout=timeout)

        def kill_tree(self) -> None:
            if self._proc.poll() is None:
                self._proc.kill()

        def close(self) -> None:
            self.kill_tree()
            for stream in (self.stdin, self.stdout, self.stderr):
                if stream is not None:
                    with contextlib.suppress(Exception):
                        stream.close()
            self.stdin = None
            self.stdout = None
            self.stderr = None

    def spawn_contained_child(
        args: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
    ) -> ChildProcessHandle:
        proc: subprocess.Popen[str] = subprocess.Popen(
            list(args),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            encoding="utf-8",
            cwd=str(cwd),
            env=dict(env),
        )
        return PosixChildProcess(proc)
