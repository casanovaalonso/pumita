"""CPU-only checks for transfer_probe. No HIP installation is required."""
import ctypes as ct
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import transfer_probe as probe


class FakeHip:
    """Keep asynchronous copies pending until a synchronization."""

    def __init__(self):
        self.memory, self.events, self.pending = {}, set(), []
        self.batches, self.readbacks = [], 0

    def hipMalloc(self, handle, size):
        data = ct.create_string_buffer(size)
        handle._obj.value = address = ct.addressof(data)
        self.memory[address] = data
        return 0

    def hipFree(self, handle):
        del self.memory[handle.value]
        return 0

    def hipEventCreate(self, handle):
        handle._obj.value = len(self.events) + 1
        self.events.add(handle._obj.value)
        return 0

    def hipEventDestroy(self, handle):
        self.events.remove(handle.value)
        return 0

    def hipEventRecord(self, handle, stream):
        if handle.value == 1:
            self.batches.append([])
        return 0

    def hipEventElapsedTime(self, elapsed, start, end):
        elapsed._obj.value = 2.
        return 0

    def hipMemcpy(self, dst, src, size, kind):
        if kind == 3:
            self.batches[-1].append("sync")
        elif kind == 2:
            self.readbacks += 1
        ct.memmove(dst, src, size)
        return 0

    def hipMemcpyAsync(self, dst, src, size, kind, stream):
        self.batches[-1].append("async")
        self.pending.append((dst, src, size))
        return 0

    def hipDeviceSynchronize(self):
        self.batches[-1].append("wait")
        return self.hipEventSynchronize(None)

    def hipEventSynchronize(self, handle):
        for args in self.pending:
            ct.memmove(*args)
        self.pending.clear()
        return 0


class TransferTest(TestCase):
    def setUp(self):
        self.hip = FakeHip()
        self.raw = np.arange(64, dtype=np.uint8)

    def tearDown(self):
        self.assertFalse(self.hip.memory or self.hip.events or self.hip.pending)

    def test_sweep(self):
        with patch.object(probe, "clock", side_effect=[0., .004] * 6):
            report = probe.sweep(self.hip, self.raw, rounds=2)
        sync = ["sync", "wait"] * 8
        grouped = ["async"] * 8
        self.assertEqual(self.hip.batches, [sync, grouped, sync, grouped, grouped, sync])
        self.assertEqual(self.hip.readbacks, 6 * 8)
        for mode in ("sync", "grouped"):
            for timer, ms in (("event", 2.), ("wall", 4.)):
                summary = report[mode][timer]
                self.assertEqual(summary["ms"], [ms, ms])
                self.assertEqual(summary["median_ms"], ms)
                self.assertEqual(summary["payload_GB_s"], 512 / ms / 1e6)
                self.assertEqual(summary["effective_GB_s"], 1024 / ms / 1e6)

    def test_dropped_copy_after_warmup(self):
        submit = self.hip.hipMemcpyAsync

        def drop_last(*args):
            if len(self.hip.batches) == 4 and len(self.hip.pending) == 7:
                return 0
            return submit(*args)

        self.hip.hipMemcpyAsync = drop_last
        with self.assertRaisesRegex(ValueError, "grouped.*7"):
            probe.sweep(self.hip, self.raw, rounds=1)

    def test_swapped_inputs(self):
        def swap(handle):
            queue = self.hip.pending
            if queue:
                (a, x, n), (b, y, _) = queue[:2]
                queue[:2] = [(a, y, n), (b, x, n)]
            return FakeHip.hipEventSynchronize(self.hip, handle)

        self.hip.hipEventSynchronize = swap
        with self.assertRaisesRegex(ValueError, "grouped.*0"):
            probe.sweep(self.hip, self.raw, rounds=1)

    def test_signed_zero_is_not_byte_identical(self):
        copy = self.hip.hipMemcpy

        def flip_sign(dst, src, size, kind):
            status = copy(dst, src, size, kind)
            if kind == 3:
                ct.c_ubyte.from_address(dst+size-1).value ^= 0x80
            return status

        self.hip.hipMemcpy = flip_sign
        with self.assertRaisesRegex(ValueError, "sync.*0"):
            probe.sweep(self.hip, np.zeros(16, dtype="<f4"), rounds=1)


if __name__ == "__main__":
    main()
