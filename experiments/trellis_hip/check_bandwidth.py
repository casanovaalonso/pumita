"""CPU-only tests for the HIP bandwidth sweep. No driver or DLL required."""
import ctypes as ct
from unittest import TestCase, main
from unittest.mock import Mock

import bandwidth as bw


class BandwidthTest(TestCase):
    def test_schedule_and_rates(self):
        names = {config: name for name, config in bw.CONFIGS.items()}
        observed = []

        def fake(mib, copies, trials, count, device):
            self.assertEqual((mib, copies, count), (128, 4, 13 * 5))
            device._obj.max_threads = 2048
            for i, t in enumerate(trials):
                if i % 13 == 0:
                    observed.append([])
                observed[-1].append(names[t.threads, t.width, t.unroll])
                if t.threads:
                    t.registers = 12
                    t.active_blocks = 1024 // t.threads
                t.event_ms = [100, 200, 1, 2, 5][i // 13]
                t.wall_ms = 2 * t.event_ms

        report = bw.sweep(fake, warmup=2, rounds=3)
        self.assertEqual(observed, report["order_including_warmup"])
        self.assertGreater(len(set(map(tuple, observed))), 1)
        for row in observed:
            self.assertCountEqual(row, bw.CONFIGS.keys())
        self.assertEqual(report["payload_bytes"], 512 * 1024**2)
        self.assertEqual(report["effective_bytes"], 1024**3)
        for name, result in report["results"].items():
            if name == "hipMemcpyAsync":
                self.assertIsNone(result["kernel"])
            else:
                self.assertEqual(result["kernel"]["estimated_occupancy"], .5)
            self.assertEqual(result["event"]["ms"], [1, 2, 5])
            self.assertEqual(result["wall"]["ms"], [2, 4, 10])
            self.assertEqual(result["event"]["mad_ms"], 1)
            self.assertEqual(result["wall"]["median_ms"], 4)
            self.assertEqual(result["event"]["effective_GB_s"], 1024**3 / 2e6)
            self.assertEqual(result["wall"]["payload_GB_s"], 512 * 1024**2 / 4e6)

    def test_exact_tiles(self):
        self.assertEqual((ct.sizeof(bw.Trial), ct.sizeof(bw.Device)), (28, 280))
        for threads, width, unroll in bw.CONFIGS.values():
            if not threads:
                continue
            self.assertEqual(1024**2 % (threads * width * unroll), 0)
            indices = [lane + j * threads for lane in range(threads) for j in range(unroll)]
            self.assertEqual(sorted(indices), list(range(threads * unroll)))

    def test_reject_invalid_inputs_before_running(self):
        run = Mock()
        for kwargs in (dict(mib=0), dict(copies=-1), dict(mib=257, copies=4),
                       dict(rounds=2), dict(warmup=0), dict(mib=2**32 + 128)):
            with self.assertRaises(ValueError):
                bw.sweep(run, **kwargs)
        run.assert_not_called()
        for value in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                bw.summary([1, 2, value], 1024)

    def test_gpu_verification_failure_aborts_report(self):
        with self.assertRaisesRegex(RuntimeError, "Trial 3: Copy verification failed"):
            bw.sweep(Mock(return_value=b"Trial 3: Copy verification failed"))


if __name__ == "__main__":
    main()
