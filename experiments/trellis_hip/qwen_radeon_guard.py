"""Read-only Windows and AMD counters, and a single supervised server tree (CPython x64)."""
import _winapi
from contextlib import contextmanager
import csv
import ctypes as c
from ctypes import wintypes as w
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SYSTEM = Path(os.environ["SystemRoot"]) / "System32"
KERNEL = c.WinDLL("kernel32", use_last_error=True)
KERNEL.CreateJobObjectW.argtypes = (w.LPVOID, w.LPCWSTR)
KERNEL.CreateJobObjectW.restype = w.HANDLE
KERNEL.SetInformationJobObject.argtypes = (w.HANDLE, c.c_int, w.LPVOID, w.DWORD)
KERNEL.AssignProcessToJobObject.argtypes = (w.HANDLE, w.HANDLE)
KERNEL.ResumeThread.argtypes = (w.HANDLE,)
KERNEL.ResumeThread.restype = w.DWORD
KERNEL.CloseHandle.argtypes = (w.HANDLE,)
PERF = c.WinDLL("psapi", use_last_error=True)


class Performance(c.Structure):
    _fields_ = ([("size", w.DWORD)] + [(key, c.c_size_t) for key in
                "commit limit peak total avail cache kernel paged nonpaged page".split()] +
                [(key, w.DWORD) for key in "handles processes threads".split()])


class Sensor(c.Structure):
    _fields_ = [("supported", c.c_int), ("value", c.c_int)]


class PMLog(c.Structure):
    _fields_ = [("size", c.c_int), ("sensors", Sensor * 256)]


@dataclass(frozen=True)
class Sample:
    commit_free: int
    ram_free: int
    disk_free: int
    vram_used: int
    load_pct: int
    hotspot_c: int


@contextmanager
def telemetry(volumes):
    adl = c.WinDLL(str(SYSTEM / "atiadlxx.dll"))
    buffers = []

    @c.WINFUNCTYPE(c.c_void_p, c.c_int)
    def allocate(size):
        buffers.append(c.create_string_buffer(size))
        return c.addressof(buffers[-1])

    ctx = c.c_void_p()
    if adl.ADL2_Main_Control_Create(allocate, 1, c.byref(ctx)):
        raise RuntimeError("Cannot initialize AMD ADL")
    try:
        count = c.c_int()
        if adl.ADL2_Adapter_NumberOfAdapters_Get(ctx, c.byref(count)):
            raise RuntimeError("Cannot enumerate AMD adapters")

        def read_gpu(index):
            data = PMLog(size=c.sizeof(PMLog))
            if adl.ADL2_New_QueryPMLogData_Get(ctx, index, c.byref(data)):
                return None
            # Require edge, board power, activity and hot spot on a single adapter.
            if any(data.sensors[key].supported != 1 for key in (8, 73, 19, 27)):
                return None
            return data.sensors[19].value, data.sensors[27].value

        candidates = [i for i in range(count.value) if read_gpu(i) is not None]
        if len(candidates) != 1:
            raise RuntimeError("Expected one Radeon with complete ADL telemetry")
        gpu = candidates[0]

        def sample():
            p = Performance(size=c.sizeof(Performance))
            if not PERF.GetPerformanceInfo(c.byref(p), c.sizeof(p)):
                raise c.WinError(c.get_last_error())
            vram = c.c_int64()
            stats = read_gpu(gpu)
            if stats is None or adl.ADL2_Adapter_DedicatedVRAMUsage_Get(ctx, gpu, c.byref(vram)):
                raise RuntimeError("Lost AMD telemetry")
            load, hotspot = stats
            if vram.value < 0 or not 0 <= load <= 100 or not 0 < hotspot <= 150:
                raise RuntimeError("Invalid AMD telemetry")
            free = min(shutil.disk_usage(path).free for path in volumes)
            return Sample((p.limit - p.commit) * p.page >> 20, p.avail * p.page >> 20,
                          free >> 20, vram.value, load, hotspot)

        yield sample
    finally:
        adl.ADL2_Main_Control_Destroy(ctx)


def admit(sample, commit, ram, vram):
    for i in range(4):
        if i:
            time.sleep(1)
        s = sample()
        if (s.commit_free < commit or s.ram_free < ram or s.disk_free < 20480
                or s.vram_used >= vram or s.load_pct >= 25 or s.hotspot_c >= 106):
            raise RuntimeError(f"Insufficient headroom or busy GPU (MiB): {s}")
    try:
        listing = subprocess.check_output([SYSTEM / "tasklist.exe", "/FO", "CSV", "/NH"],
                                          timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
    except subprocess.SubprocessError as exc:
        raise RuntimeError("Cannot check for other model servers") from exc
    names = {row[0].lower() for row in csv.reader(listing.decode("mbcs", "replace").splitlines())
             if len(row) >= 2 and row[1].isdigit()}
    if not names:
        raise RuntimeError("No readable process list")
    busy = names & {"basalt.exe", "compact.exe", "control.exe", "ed.exe", "llama-server.exe"}
    if busy:
        raise RuntimeError(f"Close the other engine first: {sorted(busy)}")


@contextmanager
def exclusive_job():
    """Only this launcher owns the job handle. Closing it ends the whole server tree."""
    c.set_last_error(0)
    job = KERNEL.CreateJobObjectW(None, r"Local\Pumita-Qwen4-Radeon")
    if not job:
        raise c.WinError(c.get_last_error())
    try:
        if c.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
            raise RuntimeError("A supervised Pumita session is already running")
        # x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION. Only LimitFlags is nonzero.
        limits = (w.DWORD * 36)()
        limits[4] = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not KERNEL.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)):
            raise c.WinError(c.get_last_error())
        yield job
    finally:
        KERNEL.CloseHandle(job)


def supervise(job, sample, args, cwd, env):
    # Assign the suspended process before even a venv redirector can spawn children.
    command = subprocess.list2cmdline([sys.executable, "-s", "-B", "-m", "serve.server", *args])
    process, thread, _, _ = _winapi.CreateProcess(
        sys.executable, command, None, None, False, 0x4, env, str(cwd), subprocess.STARTUPINFO())
    assigned = False
    try:
        if not KERNEL.AssignProcessToJobObject(job, process):
            raise c.WinError(c.get_last_error())
        assigned = True
        if KERNEL.ResumeThread(thread) == 0xFFFFFFFF:
            raise c.WinError(c.get_last_error())
        low = 0
        while _winapi.WaitForSingleObject(process, 500) == _winapi.WAIT_TIMEOUT:
            s = sample()
            low = low + 1 if s.ram_free < 512 else 0
            if s.commit_free < 3584 or s.disk_free < 8192 or low >= 4 or s.hotspot_c >= 106:
                raise RuntimeError(f"Stopping this server to protect system resources (MiB): {s}")
        return _winapi.GetExitCodeProcess(process)
    finally:
        try:
            if not assigned:
                _winapi.TerminateProcess(process, 1)
        finally:
            _winapi.CloseHandle(thread)
            _winapi.CloseHandle(process)
