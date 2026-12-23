"""Memory-aware scheduling for immutable banks of expert projections."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from hashlib import sha256
import ctypes as ct
import os
from pathlib import Path
from threading import current_thread
from statistics import median
from time import perf_counter

import numpy as np
from hip_encoder import check

ptr, uint = ct.c_void_p, ct.c_uint
SEARCH_CONFIGS = {f"{mode}-{t}": (t, int(mode == "global"))
                  for mode in ("lds", "global") for t in (256, 384, 512)}


def workspace(n, rows, batch):
    """Explicit device allocations in the tiled encoder, excluding runtime overhead."""
    return 16388 + batch*(20*n*n + n*n//32 + 260*n + 12 + 8*rows*n +
                          328*rows + rows*n//64*18)


def layer_windows(layers, experts, n, rows, batch, streams, available):
    """Partition independent layers while reserving the chosen workspaces."""
    if not (layers > 0 and experts > 0 and 1 <= batch <= 32 and experts % batch == 0
            and 1 <= streams <= 4 and 0 < n <= 16384 and n % 64 == 0
            and 0 < rows <= 65535 and batch*n*max(n, rows) < 2**32):
        raise ValueError("Invalid layer plan")
    bank_bytes = 4*experts*n*(n+rows)
    window = min(65535//experts, (available-streams*workspace(n, rows, batch))//bank_bytes)
    while window < 1 and streams > 1:
        streams -= 1
        window = min(65535//experts, (available-streams*workspace(n, rows, batch))//bank_bytes)
    if window < 1:
        raise MemoryError("One layer cannot fit this batch")
    for i in range(0, layers, window):
        count = min(window, layers-i)
        yield i, count, min(streams, count*experts//batch)


def encode_layers(dll, table, load, layers, experts, n, rows, batch, streams, *, snapshot=False):
    """Load independent layers by zero-based index and yield ordered output windows."""
    first = 0
    while first < layers:
        _, count, depth = next(layer_windows(layers-first, experts, n, rows, batch,
                                             streams, available_bytes(dll)))
        parts = [load(i) for i in range(first, first+count)]
        for raw, counts, weights in parts:
            if (raw.shape != (experts,n,n) or counts.shape != (experts,)
                    or weights.shape != (experts,rows,n)):
                raise ValueError("Unexpected layer shape")
        values = tuple(np.concatenate(a) for a in zip(*parts))
        del parts
        with resident(dll, *values, table) as bank, bank.schedule(batch, depth) as replay:
            del values
            result = replay(snapshot)
        yield first, count, depth, result
        first += count


def plans(size, n, rows, available):
    """Try up to three large divisors and up to four independent streams."""
    divisors = [b for b in range(min(size, 32), 0, -1) if size % b == 0
                and b*n*max(n, rows) < 2**32 and workspace(n, rows, b) <= available]
    for batch in divisors[:3]:
        for streams in (1, 2, 3, 4):
            if streams*batch <= size and streams*workspace(n, rows, batch) <= available:
                yield batch, streams, False
                # Bound the number of captured graphs per schedule.
                if size//batch <= 8:
                    yield batch, streams, True


def hashes(output, lower):
    return sha256(output).hexdigest(), sha256(np.ascontiguousarray(lower)).hexdigest()


def budget(lib, reserve):
    free, total = ct.c_size_t(), ct.c_size_t()
    check(lib.free_memory(ct.byref(free), ct.byref(total)))
    return max(0, free.value - max(reserve, total.value//10))


def available_bytes(dll, reserve=512 << 20):
    with os.add_dll_directory(str(Path(os.environ["HIP_PATH"]) / "bin")):
        lib = ct.CDLL(str(Path(dll).resolve()))
    lib.free_memory.argtypes = [ptr, ptr]
    lib.free_memory.restype = ct.c_char_p
    return budget(lib, reserve)


@contextmanager
def resident(dll, raw, counts, weights, table, reserve=512 << 20):
    """Own a same-shape device bank. Keep at least 10% of device memory free."""
    raw, weights = np.ascontiguousarray(raw), np.ascontiguousarray(weights)
    counts = np.asarray(counts)
    if weights.ndim != 3 or weights.dtype != np.float32 or not np.isfinite(weights).all():
        raise ValueError("Expected finite FP32 expert weights")
    if raw.dtype != np.float32:
        raise ValueError("Expected FP32 moments")
    with _bank(dll, raw, counts, weights, table, reserve, None) as bank:
        yield bank


@contextmanager
def torch_resident(dll, raw, counts, weights, table, reserve=512 << 20):
    """Own copies of contiguous ROCm tensors. Call from their producer stream."""
    import torch
    if not torch.version.hip or not torch.version.hip.startswith("7."):
        raise RuntimeError("Expected PyTorch ROCm 7 and matching HIP 7 DLL")
    device = torch.cuda.current_device()
    if any(not t.is_cuda or t.device.index != device or t.dtype != torch.float32 or t.is_neg()
           or not t.is_contiguous() for t in (raw, weights)):
        raise ValueError("Expected contiguous FP32 ROCm tensors on the current GPU")
    if weights.ndim != 3 or not torch.isfinite(weights).all().item():
        raise ValueError("Invalid device weights")
    counts = counts.detach().cpu().numpy()
    torch.cuda.current_stream().synchronize()
    with torch.cuda.device(device), _bank(dll, raw, counts, weights, table, reserve, device) as bank:
        yield bank


@contextmanager
def _bank(dll, raw, counts, weights, table, reserve, device):
    size, rows, n = weights.shape
    if not (1 <= size <= 65535 and 1 <= rows <= 65535 and 0 < n <= 16384 and n % 64 == 0
            and raw.shape == (size,n,n)
            and counts.shape == (size,) and counts.dtype.kind in "ui"
            and np.all(counts > 0) and np.all(counts <= 0xffffffff)):
        raise ValueError("Invalid bank dimensions, moment type or counts")
    counts = np.ascontiguousarray(counts, dtype=np.uint32)
    with os.add_dll_directory(str(Path(os.environ["HIP_PATH"]) / "bin")):
        lib = ct.CDLL(str(Path(dll).resolve()))
    table = np.array(table, dtype=np.float32, order="C", copy=True)
    if table.shape != (4096,) or not np.isfinite(table).all():
        raise ValueError("Invalid Trellis levels")
    lib.destroy_schedule.argtypes = [ptr]
    lib.destroy_schedule.restype = None
    lib.destroy_bank.argtypes = [ptr]
    lib.destroy_bank.restype = None
    for fn, args in [(lib.free_memory, [ptr, ptr]),
                     (lib.create_bank, [ptr, uint, uint, uint, ptr, ptr, ptr]),
                     (lib.create_schedule, [ptr, ptr, uint, uint, ptr, uint]),
                     (lib.replay_schedule, [ptr, ptr, ct.c_size_t, ptr, ct.c_size_t])]:
        fn.argtypes = args
        fn.restype = ct.c_char_p
    if raw.nbytes + weights.nbytes + workspace(n, rows, 1) > budget(lib, reserve):
        raise MemoryError("Split the bank before uploading to preserve device headroom")
    handle = ptr()
    if device is None:
        check(lib.create_bank(ct.byref(handle), n, rows, size, raw.ctypes.data,
                              weights.ctypes.data, counts.ctypes.data))
    else:
        fn = lib.create_device_bank
        fn.restype = ct.c_char_p
        fn.argtypes = [*lib.create_bank.argtypes, ct.c_int]
        check(fn(ct.byref(handle), n, rows, size, raw.data_ptr(),
                 weights.data_ptr(), counts.ctypes.data, device))
    try:
        yield Bank(lib, handle, n, rows, size, table.tobytes(), reserve, current_thread(), device)
    finally:
        lib.destroy_bank(handle)
        handle.value = None


@dataclass(frozen=True)
class Bank:
    lib: ct.CDLL
    handle: ptr
    n: int
    rows: int
    size: int
    _table: bytes
    reserve: int
    owner: object
    device: int | None

    def check(self):
        if not self.handle or current_thread() is not self.owner:
            raise RuntimeError("Closed bank or incorrect thread")
        if self.device is not None:
            import torch
            if torch.cuda.current_device() != self.device:
                raise RuntimeError("HIP bank device changed")

    def tune(self, *, repeats=3, expected_replays=1, reference=None):
        """Calibrate once per device and shape, then reuse the returned schedule.

        Include construction cost amortized over the expected reuse count.
        Discard timing candidates outside the current workspace budget.
        """
        self.check()
        if repeats < 1 or expected_replays < 1:
            raise ValueError("Positive repeat and replay counts required")
        records = []
        available = budget(self.lib, self.reserve)
        for config in plans(self.size, self.n, self.rows, available):
            start = perf_counter()
            with ExitStack() as stack:
                try:
                    replay = stack.enter_context(self.schedule(*config))
                except MemoryError:
                    continue
                setup = (perf_counter()-start)*1000
                actual = hashes(*replay(snapshot=True))
                if reference is None:
                    reference = actual
                if actual != reference:
                    raise ValueError(f"Factor or packed output mismatch for {config}")
                samples = []
                for _ in range(repeats):
                    start = perf_counter()
                    result = replay()
                    samples.append((perf_counter()-start)*1000)
                    if sha256(result).hexdigest() != reference[0]:
                        raise ValueError(f"Unstable packed output for {config}")
            cost = median(samples)+setup/expected_replays
            records.append(dict(config=config, setup_ms=setup, samples_ms=samples,
                                median_ms=median(samples), cost_ms=cost,
                                workspace_bytes=config[1]*workspace(self.n, self.rows, config[0])))
        if not records:
            raise MemoryError("No schedule fits the current VRAM budget")
        return min(records, key=lambda x: x["cost_ms"])["config"], records

    @contextmanager
    def auto(self, records=(), expected_replays=1):
        """Reuse measurements for this shape. Recheck memory at every allocation."""
        self.check()
        if expected_replays < 1:
            raise ValueError("Positive replay count required")
        available = budget(self.lib, self.reserve)
        choices = list(plans(self.size, self.n, self.rows, available))
        costs = {tuple(r["config"]): r["median_ms"] + r["setup_ms"]/expected_replays
                 for r in records}
        # With no measurements, prefer one simple launch over graph capture.
        candidates = [cfg for cfg in choices if cfg in costs or not cfg[2]]
        candidates.sort(key=lambda cfg: costs.get(cfg, float("inf")))
        with ExitStack() as stack:
            for cfg in candidates:
                try:
                    replay = stack.enter_context(self.schedule(*cfg))
                except MemoryError:
                    continue
                yield cfg, replay
                return
        raise MemoryError("No resident schedule fits the current VRAM budget")

    @contextmanager
    def schedule(self, batch, streams=1, graph=False, *, search=None):
        self.check()
        if type(batch) is not int or not 1 <= batch <= 32 or self.size % batch:
            raise ValueError("Expected an exact batch divisor up to 32")
        if type(streams) is not int or streams not in (1, 2, 3, 4) or streams*batch > self.size:
            raise ValueError("Invalid number of independent streams")
        if graph and self.size//batch > 8:
            raise ValueError("At most eight graphs per schedule")
        if streams*workspace(self.n, self.rows, batch) > budget(self.lib, self.reserve):
            raise MemoryError("Insufficient HIP workspace")
        handle = ptr()
        args = (ct.byref(handle), self.handle, batch, streams, self._table, int(graph))
        if search is None:
            error = self.lib.create_schedule(*args)
        else:
            if search not in SEARCH_CONFIGS:
                raise ValueError("Invalid search configuration")
            create = self.lib.create_search_schedule
            create.argtypes = [*self.lib.create_schedule.argtypes, uint, uint]
            create.restype = ct.c_char_p
            error = create(*args, *SEARCH_CONFIGS[search])
        if error and (b"out of memory" in error.lower() or b"hipErrorOutOfMemory" in error):
            raise MemoryError(error.decode(errors="replace"))
        check(error)
        try:
            def replay(snapshot=False):
                self.check()
                if not handle:
                    raise RuntimeError("Closed schedule")
                output = np.empty((self.size,self.rows,self.n//64*18), dtype="u1")
                lower = np.empty((self.size,self.n,self.n), dtype="f8") if snapshot else None
                check(self.lib.replay_schedule(handle, output.ctypes.data, output.nbytes,
                                               lower.ctypes.data if snapshot else None,
                                               lower.nbytes if snapshot else 0))
                if snapshot:
                    return output, np.tril(lower.swapaxes(1,2))
                return output
            yield replay
        finally:
            self.lib.destroy_schedule(handle)
            handle.value = None
