"""CPU contract tests. No DLL loads, devices or production locks required."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_rocblas as qr


class Contracts(unittest.TestCase):
    def test_device_and_control_threads_required_before_loading_hip(self):
        env = dict(HIP_VISIBLE_DEVICES="1", OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="6")
        self.assertEqual(qr.environment(env), env)
        for key, value in (("HIP_VISIBLE_DEVICES", ""), ("HIP_VISIBLE_DEVICES", "0,1"),
                           ("HIP_VISIBLE_DEVICES", "-1"), ("OPENBLAS_NUM_THREADS", "1"),
                           ("OMP_NUM_THREADS", "8")):
            with self.assertRaises(ValueError):
                qr.environment({**env, key: value})
        with self.assertRaises(ValueError):
            qr.environment({})

    def test_device_routes_preserve_empty_expert_and_token_order(self):
        rows = [np.array([0, 3]), np.array([], "i8"), np.array([1, 2, 3])]
        idx, offsets = qr.routes(rows, 4)
        self.assertEqual(idx.tolist(), [0, 3, 1, 2, 3])
        self.assertEqual(offsets.tolist(), [0, 2, 2, 5])
        for a in (idx, offsets):
            self.assertEqual(a.dtype, np.uint32)
            self.assertTrue(a.flags.c_contiguous)

    def test_reject_bad_routes_before_cast_or_dispatch(self):
        for row in ([-1], [4], [2, 2], [1, 0], [1.0], [2**32], [[1]]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                qr.routes([np.array(row)], 4)

    def test_bf16_layout_checked_before_accessing_foreign_memory(self):
        with patch.multiple(qr, WIDTH=4, MID=2, BATCH=2, EXPERTS=2):
            x = np.zeros((3, 4), "<u2")
            gu = np.ones((2, 4, 4), "<u2")
            d = np.ones((2, 4, 2), "<u2")
            rows = [np.arange(2), np.arange(3)]
            qr.validate(gu, d, x, rows, 2)
            with patch.object(qr, "EXPERTS", 4), self.assertRaises(ValueError):
                qr.validate(gu, d, x, rows, 2)
            for args in [(gu, d, x, rows, 0), (gu, d, x, rows, 3),
                         (gu, d, x.astype("f"), rows, 1), (gu, d, x[:, ::-1], rows, 1),
                         (gu, d[:1], x, rows, 1), (gu[:1], d[:1], x, rows[:1], 1),
                         (gu, d, x, rows[:1], 1), (gu, d, x[:, :2], rows, 1)]:
                with self.assertRaises(ValueError):
                    qr.validate(*args)

    def test_distinct_outputs_on_different_depths_block_speed_claim(self):
        pair = (np.array([4, 9], "u1"), np.array([4, 8], "u1"))
        with self.assertRaises(ValueError):
            qr.require_same(*pair)
        qr.require_same(pair[0], pair[0].copy())

    def test_bad_manifest_or_report_cannot_contaminate_the_control(self):
        from qwen_bf16_run import BASE_HEADER
        meta = dict(format="trellis-h64-circular-v1", table_sha256=qr.TABLE_SHA256,
                    base_header_sha256=BASE_HEADER, layers={str(i): "f"*64 for i in range(40)})
        qr.validate_manifest(meta)
        for key in meta:
            with self.assertRaises(ValueError):
                qr.validate_manifest({**meta, key: "bogus"})
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)/"worker"
            work.mkdir()
            with self.assertRaises(ValueError):
                qr.validate_report(work/"extra.json", work)
            qr.validate_report(Path(tmp)/"new.json", work)

    @unittest.skipUnless(sys.platform == "win32", "Windows worker lock")
    def test_incomplete_or_busy_job_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work/"banks").mkdir()
            (work/"gpu.lock").touch()
            with self.assertRaises(ValueError), qr.exclusive(work):
                self.fail("Incomplete sweep accepted")
            (work/"banks/manifest.json").write_text("{}")
            with qr.exclusive(work):
                with self.assertRaises(OSError), qr.exclusive(work):
                    self.fail("Worker lock ignored")
            with qr.exclusive(work):
                pass
