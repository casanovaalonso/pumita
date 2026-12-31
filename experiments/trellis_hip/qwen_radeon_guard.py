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

from qwen_hip_identity import MODEL, selected_pci

SYSTEM = Path(os.environ["SystemRoot"]) / "System32"
JOB_NAME = r"Local\Pumita-Qwen4-Radeon"
KERNEL = c.WinDLL("kernel32", use_last_error=True)
KERNEL.CreateJobObjectW.argtypes = (w.LPVOID, w.LPCWSTR)
KERNEL.CreateJobObjectW.restype = w.HANDLE
KERNEL.SetInformationJobObject.argtypes = (w.HANDLE, c.c_int, w.LPVOID, w.DWORD)
KERNEL.AssignProcessToJobObject.argtypes = (w.HANDLE, w.HANDLE)
KERNEL.TerminateJobObject.argtypes = (w.HANDLE, w.UINT)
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


class AdapterInfo(c.Structure):
    """Windows ADL AdapterInfo. The adapter index need not equal its array position."""
    _fields_ = [
        ("size", c.c_int), ("index", c.c_int), ("udid", c.c_char * 256),
        ("bus", c.c_int), ("device", c.c_int), ("function", c.c_int), ("vendor", c.c_int),
        ("name", c.c_char * 256), ("display", c.c_char * 256),
        ("present", c.c_int), ("exist", c.c_int),
        ("driver", c.c_char * 256), ("driver_ext", c.c_char * 256),
        ("pnp", c.c_char * 256), ("os_display", c.c_int),
    ]

    @property
    def pci(self):
        return f"0000:{self.bus:02x}:{self.device:02x}.{self.function:x}"


def _adapter(adl, ctx, pci, read_gpu):
    count = c.c_int()
    if adl.ADL2_Adapter_NumberOfAdapters_Get(ctx, c.byref(count)) or not 1 <= count.value <= 4096:
        raise RuntimeError("Cannot enumerate AMD adapters")
    adapters = (AdapterInfo * count.value)()
    for row in adapters:
        row.size = c.sizeof(AdapterInfo)
    if adl.ADL2_Adapter_AdapterInfo_Get(ctx, adapters, c.sizeof(adapters)):
        raise RuntimeError("Cannot read AMD adapter identities")
    # Multiple DISPLAY outputs can share one physical card. HIP has already
    # established a unique BDF. Only accept matching AMD identities at that BDF.
    matches = set()
    for row in adapters:
        if row.pci != pci:
            continue
        if (row.index < 0 or row.vendor not in (1002, 0x1002)
                or row.name.strip() != MODEL.encode("ascii")):
            raise RuntimeError(f"Conflicting AMD adapter identity at {pci}: {row.name!r}")
        if row.present == 1 and row.exist == 1:
            matches.add(row.index)
    if any(row.index in matches and row.pci != pci for row in adapters):
        raise RuntimeError(f"Ambiguous ADL adapter index at {pci}")
    for index in sorted(matches):
        if read_gpu(index) is not None:
            return index
    raise RuntimeError(f"No {MODEL} with complete ADL telemetry at {pci}")


@dataclass(frozen=True)
class Sample:
    commit_free: int
    ram_free: int
    disk_free: int
    vram_used: int
    load_pct: int
    hotspot_c: int


@contextmanager
def telemetry(volumes, ordinal, env):
    pci = selected_pci(ordinal, env)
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
        def read_gpu(index):
            data = PMLog(size=c.sizeof(PMLog))
            if adl.ADL2_New_QueryPMLogData_Get(ctx, index, c.byref(data)):
                return None
            # Require edge, board power, activity and hot spot on a single adapter.
            if any(data.sensors[key].supported != 1 for key in (8, 73, 19, 27)):
                return None
            vram = c.c_int64(0xFFFFFFFF)
            if adl.ADL2_Adapter_DedicatedVRAMUsage_Get(ctx, index, c.byref(vram)):
                return None
            load, hotspot = data.sensors[19].value, data.sensors[27].value
            if not 0 <= vram.value < 0xFFFFFFFF or not 0 <= load <= 100 or not 0 < hotspot <= 150:
                raise RuntimeError("Invalid AMD telemetry")
            return vram.value, load, hotspot

        gpu = _adapter(adl, ctx, pci, read_gpu)
        print(f"Verified {MODEL} at PCI {pci} (physical HIP {ordinal}, server HIP 0, ADL {gpu})",
              flush=True)

        def sample():
            p = Performance(size=c.sizeof(Performance))
            if not PERF.GetPerformanceInfo(c.byref(p), c.sizeof(p)):
                raise c.WinError(c.get_last_error())
            if not p.page or not p.total or p.avail > p.total or not 0 < p.commit <= p.limit:
                raise RuntimeError("Invalid system memory counters")
            stats = read_gpu(gpu)
            if stats is None:
                raise RuntimeError("Lost AMD telemetry")
            free = min(shutil.disk_usage(path).free for path in volumes)
            return Sample((p.limit - p.commit) * p.page >> 20, p.avail * p.page >> 20,
                          free >> 20, *stats)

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
    names = set()
    try:
        for row in csv.reader(listing.decode("mbcs", "replace").splitlines(), strict=True):
            if not row:
                continue
            if len(row) < 2 or not row[0] or not row[1].isdigit():
                raise RuntimeError("Incomplete process list")
            names.add(row[0].lower())
    except csv.Error as exc:
        raise RuntimeError("Cannot parse process list") from exc
    if not names:
        raise RuntimeError("No readable process list")
    busy = names & {"basalt.exe", "compact.exe", "control.exe", "ed.exe", "llama-server.exe"}
    if busy:
        raise RuntimeError(f"Close the other engine first: {sorted(busy)}")


@contextmanager
def exclusive_job():
    """Only this launcher owns the job handle. Closing it ends the whole server tree."""
    c.set_last_error(0)
    job = KERNEL.CreateJobObjectW(None, JOB_NAME)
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
        suspended = KERNEL.ResumeThread(thread)
        if suspended == 0xFFFFFFFF:
            raise c.WinError(c.get_last_error())
        if suspended != 1:
            raise RuntimeError("Unexpected server suspension count")
        low = 0
        while True:
            status = _winapi.WaitForSingleObject(process, 500)
            if status == _winapi.WAIT_OBJECT_0:
                return _winapi.GetExitCodeProcess(process)
            if status != _winapi.WAIT_TIMEOUT:
                raise RuntimeError(f"Unexpected server wait status {status}")
            s = sample()
            low = low + 1 if s.ram_free < 512 else 0
            if s.commit_free < 3584 or s.disk_free < 8192 or low >= 4 or s.hotspot_c >= 106:
                raise RuntimeError(f"Stopping this server to protect system resources (MiB): {s}")
    finally:
        try:
            # Stop descendants before ADL teardown, even on Ctrl+C, counter
            # failure or early exit of the Python server. Job close is a backup.
            if assigned:
                if not KERNEL.TerminateJobObject(job, 1):
                    raise c.WinError(c.get_last_error())
            else:
                _winapi.TerminateProcess(process, 1)
        finally:
            _winapi.CloseHandle(thread)
            _winapi.CloseHandle(process)
