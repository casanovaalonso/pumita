"""Single-PID Windows development probe, not a P05 certification.

python -B tools/bench_package.py --root CORE --cwd WORK --out NEW.json -- bin/quant-amd.exe convert ...
The target inherits the console and environment. Use a native executable, not a
launcher. Module enumeration is sampled and may miss short-lived dependencies.
"""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import ctypes as C
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import threading

MiB = 1 << 20
GiB = 1 << 30
LIMITS = dict(zip_bytes=50 * MiB, installed_bytes=150 * MiB, private_bytes=26 * GiB,
              gpu_local_bytes=15 * GiB, gpu_shared_delta_bytes=GiB)


@dataclass
class BudgetReport:
    installed_bytes: int
    files: list
    external_modules: list
    windows_modules: list
    failures: list
    pending: list
    coverage: dict
    certified: bool = False


def inventory(root):
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"External package link: {path}")
        if path.is_file():
            with path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            files.append(dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=sha))
    return files


def sampling_coverage(trace):
    """Include both endpoints so a late first or early last reading counts."""
    samples = trace.get("samples", [])
    duration = trace.get("observed_s")
    metrics = ["private", "working_set", "available", "modules_ok"]
    if trace.get("gpu_requested", True):
        metrics.extend(("Local", "Dedicated", "Shared"))
    coverage = {}
    for metric in metrics:
        times = [s["t_ms"] for s in samples if s.get(metric) is not None
                 and (metric != "modules_ok" or s[metric])]
        gap = None
        if duration is not None:
            endpoints = [0, *times, duration * 1000]
            gap = max(b-a for a, b in zip(endpoints, endpoints[1:]))
        coverage[metric] = dict(valid=len(times), total=len(samples), max_gap_ms=gap)
    return coverage


def audit_package(root, trace, limits=LIMITS):
    root = Path(root).resolve(strict=True)
    files = inventory(root)
    size = sum(f["bytes"] for f in files)
    windows = Path(os.environ["SystemRoot"]).resolve() if os.name == "nt" else None
    system, external = [], []
    for name in trace.get("modules", []):
        path = Path(name).resolve()
        if not path.is_relative_to(root):
            (system if windows and path.is_relative_to(windows) else external).append(name)
    failed = []
    pending = ["process_tree", "transient_modules", "allocation_cross_check", "clean_host"]
    if trace.get("timed_out"):
        failed.append("timeout")
    if trace.get("probe_error"):
        failed.append("probe_error")
    if (trace.get("job_total_processes") or 0) > 1:
        failed.append("unmeasured_children")
    if trace.get("job_active_after_cleanup"):
        failed.append("cleanup_incomplete")
    if external:
        failed.append("external_modules")
    if not trace.get("modules") or any(e.startswith("module snapshot:") for e in trace.get("errors", [])):
        pending.append("modules")
    if trace.get("surviving_children"):
        failed.append("surviving_children")
    if trace.get("exit_code") != 0:
        failed.append("exit_code")
    if trace.get("max_gap_ms", 101) > 100:
        pending.append("sampling_100ms")
    coverage = sampling_coverage(trace)
    labels = {"Local": "gpu_local_bytes", "Shared": "gpu_shared_pid_bytes",
              "Dedicated": "gpu_dedicated_pid_bytes", "modules_ok": "modules",
              "private": "private_bytes", "working_set": "working_set_bytes",
              "available": "min_available_bytes"}
    for metric, info in coverage.items():
        if not info["valid"] or info["max_gap_ms"] is None or info["max_gap_ms"] > 100:
            pending.extend(("sampling_100ms", labels[metric]))
        elif info["valid"] < info["total"]:
            pending.append(labels[metric])
    for key, limit in limits.items():
        value = size if key == "installed_bytes" else trace.get(key)
        if value is None:
            pending.append(key)
        elif value > limit:
            failed.append(key)
    return BudgetReport(size, files, external, system, failed, list(dict.fromkeys(pending)), coverage)


def pid_usage(rows, pid):
    matches = [(status, value) for name, status, value in rows if name.startswith(f"pid_{pid}_")]
    if not matches or any(status not in (0, 1) or value < 0 for status, value in matches):
        return None
    return sum(value for _, value in matches)


class CounterItem(C.Structure):
    _fields_ = [("name", C.c_wchar_p), ("status", C.c_uint32), ("value", C.c_int64)]


class GpuCounters:
    """English wildcard counter pattern from ldlq_bench.Meter, scoped to this PID."""

    def __init__(self):
        self.api = C.WinDLL("pdh", use_last_error=True)
        self.query = C.c_void_p()
        self.counters = {}
        self.errors = set()
        rc = self.api.PdhOpenQueryW(None, 0, C.byref(self.query))
        if rc:
            raise OSError(f"PdhOpenQueryW: 0x{rc & 0xffffffff:08x}")
        for label in ("Local", "Dedicated", "Shared"):
            counter = C.c_void_p()
            path = r"\GPU Process Memory(*)" + "\\" + label + " Usage"
            rc = self.api.PdhAddEnglishCounterW(self.query, path, 0, C.byref(counter))
            if rc == 0:
                self.counters[label] = counter
            else:
                self.errors.add(f"PdhAddEnglishCounterW {label}: 0x{rc & 0xffffffff:08x}")

    def close(self):
        self.api.PdhCloseQuery(self.query)

    def sample(self, pid):
        values = {}
        if not self.counters:
            return values
        rc = self.api.PdhCollectQueryData(self.query)
        if rc:
            self.errors.add(f"PdhCollectQueryData: 0x{rc & 0xffffffff:08x}")
            return values
        for key, counter in self.counters.items():
            size, count = C.c_uint32(), C.c_uint32()
            args = counter, 0x400, C.byref(size), C.byref(count)  # PDH_FMT_LARGE
            get = self.api.PdhGetFormattedCounterArrayW
            get(*args, None)
            if not size.value:
                continue
            buf = C.create_string_buffer(size.value)
            rc = get(*args, buf)
            if rc == 0:
                items = (CounterItem * count.value).from_buffer(buf)
                rows = [(i.name, i.status, i.value) for i in items if i.name]
                values[key] = pid_usage(rows, pid)
            else:
                self.errors.add(f"PdhGetFormattedCounterArrayW {key}: 0x{rc & 0xffffffff:08x}")
        return values


class ProcessMemory(C.Structure):
    _fields_ = [("size", C.c_uint32), ("faults", C.c_uint32),
                ("peak_ws", C.c_size_t), ("ws", C.c_size_t),
                ("quotas", C.c_size_t * 4), ("commit", C.c_size_t),
                ("peak_commit", C.c_size_t), ("private", C.c_size_t)]


class MemoryStatus(C.Structure):
    _fields_ = [("size", C.c_uint32), ("load", C.c_uint32),
                ("total", C.c_uint64), ("available", C.c_uint64), ("rest", C.c_uint64 * 5)]


def modules(api, handle):
    count = 128
    while True:
        items = (C.c_void_p * count)()
        needed = C.c_uint32()
        if not api.K32EnumProcessModules(handle, items, C.sizeof(items), C.byref(needed)):
            raise C.WinError(C.get_last_error())
        count = needed.value // C.sizeof(C.c_void_p)
        if count <= len(items):
            break
    buf = C.create_unicode_buffer(32768)
    for item in items[:count]:
        if not api.K32GetModuleFileNameExW(handle, C.c_void_p(item), buf, len(buf)):
            raise C.WinError(C.get_last_error())
        yield buf.value


def process_times(api, handle):
    # FILETIME is in 100 ns units. Exit timestamp is available after wait.
    fields = [C.c_uint64() for _ in range(4)]
    if not api.GetProcessTimes(handle, *(C.byref(f) for f in fields)):
        return None
    return (fields[1].value - fields[0].value) / 1e7


class JobLimits(C.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION (Windows x64)."""
    _fields_ = [("cpu_times", C.c_int64 * 2), ("flags", C.c_uint32),
                ("working_set", C.c_size_t * 2), ("active_limit", C.c_uint32),
                ("affinity", C.c_size_t), ("priority", C.c_uint32), ("scheduling", C.c_uint32),
                ("io", C.c_uint64 * 6), ("memory", C.c_size_t * 4)]


class JobAccounting(C.Structure):
    _fields_ = [("cpu_times", C.c_int64 * 4), ("faults", C.c_uint32),
                ("total", C.c_uint32), ("active", C.c_uint32), ("terminated", C.c_uint32)]


def suspended_process(command, cwd):
    """Keep the primary thread handle; Popen closes it before returning."""
    import _winapi as win

    startup = subprocess.STARTUPINFO()
    std = [win.GetStdHandle(i) for i in (win.STD_INPUT_HANDLE, win.STD_OUTPUT_HANDLE, win.STD_ERROR_HANDLE)]
    with ExitStack() as stack:
        # Keep redirected output without passing unrelated inheritable handles.
        handles = []
        current = win.GetCurrentProcess()
        if all(h not in (0, None, win.INVALID_HANDLE_VALUE) for h in std):
            for h in std:
                dup = win.DuplicateHandle(current, h, current, 0, True, win.DUPLICATE_SAME_ACCESS)
                stack.callback(win.CloseHandle, dup)
                handles.append(dup)
            startup.hStdInput, startup.hStdOutput, startup.hStdError = handles
            startup.dwFlags |= win.STARTF_USESTDHANDLES
            startup.lpAttributeList = {"handle_list": handles}
        return win.CreateProcess(str(command[0]), subprocess.list2cmdline(command), None, None,
                                 bool(handles), 0x4, None, str(cwd), startup)  # CREATE_SUSPENDED


class Job:
    """An unnamed, non-inheritable Job Object with no breakaway permission."""

    def __init__(self, api, handle):
        self.api = api
        self.handle = handle

    def accounting(self):
        info = JobAccounting()
        if not self.api.QueryInformationJobObject(self.handle, 1, C.byref(info), C.sizeof(info), None):
            raise C.WinError(C.get_last_error())
        return info

    def active_pids(self):
        # JOBOBJECT_BASIC_PROCESS_ID_LIST has two DWORDs followed by ULONG_PTRs.
        capacity = 32
        while True:
            data = (C.c_size_t * (1 + capacity))()
            if self.api.QueryInformationJobObject(self.handle, 3, data, C.sizeof(data), None):
                return data[1:1 + (data[0] >> 32)]
            if C.get_last_error() != 234:  # ERROR_MORE_DATA
                raise C.WinError(C.get_last_error())
            capacity *= 2

    @contextmanager
    def watchdog(self, deadline):
        """Bound the entire job even after the root exits during a slow sample."""
        expired = []
        failures = []

        def expire():
            try:
                pids = self.active_pids()
                if pids:
                    expired.append(pids)
                    self.stop(124, pids)
            except Exception as error:
                failures.append(error)

        timer = threading.Timer(max(0, deadline - time.perf_counter()), expire)
        timer.start()
        try:
            yield expired
        finally:
            # Never close or recycle the job handle while the timer can still run.
            timer.cancel()
            timer.join()
        if failures:
            raise failures[0]

    def stop(self, code, pids):
        import _winapi as win

        # Job accounting reaches zero before process handles become signaled.
        # Pin the observed processes before termination, with wait-only access.
        with ExitStack() as stack:
            handles = {}
            try:
                for pid in pids:
                    try:
                        handle = win.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
                    except OSError as error:
                        if error.winerror == 87:  # exited between enumeration and open
                            continue
                        raise
                    stack.callback(win.CloseHandle, handle)
                    handles[pid] = handle
            finally:
                if not self.api.TerminateJobObject(self.handle, code):
                    raise C.WinError(C.get_last_error())
            deadline = time.monotonic() + 5
            for pid, handle in handles.items():
                remaining = max(0, math.ceil((deadline - time.monotonic()) * 1000))
                if win.WaitForSingleObject(handle, remaining) != win.WAIT_OBJECT_0:
                    raise TimeoutError(f"job process {pid} did not signal exit")
            while self.accounting().active and time.monotonic() < deadline:
                time.sleep(.01)


@contextmanager
def managed_process(api, command, cwd):
    import _winapi as win

    api.CreateJobObjectW.restype = C.c_void_p
    job_handle = api.CreateJobObjectW(None, None)
    if not job_handle:
        raise C.WinError(C.get_last_error())
    with ExitStack() as stack:
        stack.callback(win.CloseHandle, job_handle)
        job = Job(api, C.c_void_p(job_handle))
        limits = JobLimits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not api.SetInformationJobObject(job.handle, 9, C.byref(limits), C.sizeof(limits)):
            raise C.WinError(C.get_last_error())
        process, thread, pid, _ = suspended_process(command, cwd)
        stack.callback(win.CloseHandle, process)
        stack.callback(win.CloseHandle, thread)
        try:
            if not api.AssignProcessToJobObject(job.handle, C.c_void_p(process)):
                raise C.WinError(C.get_last_error())
        except BaseException:
            # Assignment failed. Only this just-created suspended process is ours.
            win.TerminateProcess(process, 125)
            win.WaitForSingleObject(process, 5000)
            raise
        if api.ResumeThread(C.c_void_p(thread)) == -1:
            raise C.WinError(C.get_last_error())
        yield job, process, pid


def measure(command, cwd, interval_ms=50, gpu=True, samples_out=None, timeout_s=3600):
    if os.name != "nt" or C.sizeof(C.c_void_p) != 8:
        raise RuntimeError("Requires Windows x64 Python")
    if not 1 <= interval_ms <= 100:
        raise ValueError("interval_ms must be 1..100")
    import _winapi as win
    if not 0 < timeout_s <= threading.TIMEOUT_MAX:
        raise ValueError("timeout_s must be positive and finite")
    api = C.WinDLL("kernel32", use_last_error=True)
    memory, ram = ProcessMemory(), MemoryStatus()
    memory.size, ram.size = C.sizeof(memory), C.sizeof(ram)
    seen, errors = set(), set()
    samples = []
    meter = None
    if gpu:
        try:
            meter = GpuCounters()
        except OSError as error:
            errors.add(str(error))
    peak_ws = peak_commit = None
    pid = elapsed = exit_code = survivors = total = active = None
    timed_out = probe_error = False
    try:
        start = time.perf_counter()
        with managed_process(api, command, cwd) as (job, process, pid):
            def emit(event, **data):
                if samples_out is not None:
                    record = dict(event=event, pid=pid, **data)
                    print(json.dumps(record), file=samples_out, flush=True)

            deadline = start + timeout_s
            with job.watchdog(deadline) as expired:
                emit("start", t_ms=(time.perf_counter() - start) * 1000)
                handle = C.c_void_p(process)
                while win.WaitForSingleObject(process, 0) == win.WAIT_TIMEOUT:
                    if time.perf_counter() >= deadline:
                        timed_out = True
                        break
                    now = time.perf_counter()
                    sample = {"t_ms": (now - start) * 1000}
                    if api.K32GetProcessMemoryInfo(handle, C.byref(memory), memory.size):
                        sample.update(private=memory.private, working_set=memory.ws)
                        peak_ws = max(peak_ws or 0, memory.peak_ws)
                        peak_commit = max(peak_commit or 0, memory.peak_commit)
                    else:
                        errors.add(f"process memory: {C.get_last_error()}")
                    if api.GlobalMemoryStatusEx(C.byref(ram)):
                        sample["available"] = ram.available
                    else:
                        errors.add(f"available RAM: {C.get_last_error()}")
                    if meter:
                        sample.update(meter.sample(pid))
                    try:
                        loaded = set(modules(api, handle))
                        seen.update(loaded)
                        sample["modules_ok"] = bool(loaded)
                    except OSError as error:
                        sample["modules_ok"] = False
                        errors.add(f"module snapshot: {error}")
                    samples.append(sample)
                    emit("sample", **sample)
                    remaining = interval_ms / 1000 - (time.perf_counter() - now)
                    remaining = min(remaining, deadline - time.perf_counter())
                    if remaining > 0:
                        win.WaitForSingleObject(process, math.ceil(remaining * 1000))
            timed_out = timed_out or bool(expired)
            pids = expired[0] if expired else job.active_pids()
            survivors = [p for p in pids if p != pid]
            if not expired and (timed_out or survivors):
                job.stop(124 if timed_out else 125, pids)
            info = job.accounting()
            total, active = info.total, info.active
            # A terminating job can already report zero active processes before
            # the root process handle is signaled and its exit code is final.
            if win.WaitForSingleObject(process, 5000) == win.WAIT_OBJECT_0:
                exit_code = win.GetExitCodeProcess(process)
                elapsed = process_times(api, handle)
            else:
                raise RuntimeError("root process still active after cleanup")
            observed = time.perf_counter() - start
            emit("exit", t_ms=observed * 1000, exit_code=exit_code, timed_out=timed_out,
                 surviving_children=survivors, job_active_after_cleanup=active)
            if api.K32GetProcessMemoryInfo(handle, C.byref(memory), memory.size):
                peak_ws = max(peak_ws or 0, memory.peak_ws)
                peak_commit = max(peak_commit or 0, memory.peak_commit)
    except Exception as error:
        # The private job closes before this handler. Preserve any samples already collected.
        probe_error = True
        observed = time.perf_counter() - start
        errors.add(f"{type(error).__name__}: {error}")
        if samples_out is not None:
            try:
                print(json.dumps(dict(event="error", pid=pid, t_ms=observed*1000, error=str(error))),
                      file=samples_out, flush=True)
            except OSError as write_error:
                errors.add(str(write_error))
    finally:
        if meter:
            errors.update(meter.errors)
            meter.close()

    def peak(key, aggregate=max):
        return aggregate((s[key] for s in samples if s.get(key) is not None), default=None)

    times = [0, *(s["t_ms"] for s in samples), observed * 1000]
    return dict(scope="single_pid", command=list(map(str, command)), cwd=str(cwd),
                pid=pid, exit_code=exit_code, elapsed_s=elapsed, observed_s=observed,
                requested_interval_ms=interval_ms, max_gap_ms=max(b-a for a, b in zip(times, times[1:])),
                private_bytes=max((x for x in (peak_commit, peak("private")) if x is not None), default=None),
                peak_commit_os_bytes=peak_commit, sampled_private_bytes=peak("private"),
                working_set_bytes=peak_ws, sampled_working_set_bytes=peak("working_set"),
                min_available_bytes=peak("available", min), gpu_requested=gpu,
                gpu_dedicated_pid_bytes=peak("Dedicated"), gpu_shared_pid_bytes=peak("Shared"),
                gpu_local_bytes=peak("Local"), gpu_shared_delta_bytes=None, surviving_children=survivors,
                job_total_processes=total, job_active_after_cleanup=active,
                timed_out=timed_out, timeout_s=timeout_s, probe_error=probe_error,
                gpu_scope="PID sum across adapters; no idle baseline; null means unavailable",
                modules=sorted(seen), errors=sorted(errors), samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--cwd", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--samples-out", type=Path, help="new JSONL file flushed at every sample")
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--interval-ms", type=int, default=50)
    parser.add_argument("--timeout-s", type=float, default=3600,
                        help="wall clock deadline for the private Windows job (default 3600)")
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    root = args.root.resolve(strict=True)
    if not command or not root.is_dir() or not args.cwd.is_dir():
        parser.error("Provide installation, working directory and command")
    exe = (root / command[0]).resolve(strict=True)
    if not exe.is_relative_to(root) or exe.suffix.lower() != ".exe" or not exe.is_file():
        parser.error("Expected an installed .exe")
    outputs = [args.out] + ([args.samples_out] if args.samples_out else [])
    if len(set(p.resolve() for p in outputs)) != len(outputs):
        parser.error("Trace and sample paths must differ")
    for path in outputs:
        if path.resolve().is_relative_to(root):
            parser.error("Keep the trace outside the installation")
        if path.exists():
            parser.error("Trace already exists")
    if not 1 <= args.interval_ms <= 100:
        parser.error("Sampling interval must be 1..100 ms")
    if not 0 < args.timeout_s <= threading.TIMEOUT_MAX:
        parser.error("timeout-s must be positive and finite")
    zip_bytes = args.zip.stat().st_size if args.zip else None
    with args.out.open("x", encoding="utf-8") as output, (
        args.samples_out.open("x", encoding="utf-8") if args.samples_out else nullcontext()
    ) as stream:
        trace = measure([str(exe), *command[1:]], args.cwd.resolve(), args.interval_ms, not args.no_gpu, stream,
                        timeout_s=args.timeout_s)
        trace.update(root=str(root), zip_bytes=zip_bytes, limits=LIMITS)
        try:
            trace["budget"] = asdict(audit_package(root, trace))
        except (OSError, ValueError) as error:
            trace["errors"].append(f"inventory: {error}")
            trace["probe_error"] = True
            trace["budget"] = {"certified": False, "failures": ["probe_error"]}
        json.dump(trace, output, ensure_ascii=False, indent=2)
    if trace["timed_out"]:
        return 124
    if trace["probe_error"] or trace["job_active_after_cleanup"] or trace["job_total_processes"] != 1:
        return 125
    return trace["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
