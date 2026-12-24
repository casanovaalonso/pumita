"""CPU-only tests for calibration-based H64 routing and distortion."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_importance as qi


class ImportanceTests(unittest.TestCase):
    def test_normalize_only_on_recorded_ids(self):
        x = np.array([[1.], [0.]])
        router = np.array([[0.], [1000.], [np.log(3.)]])
        ids = np.array([[2, 0], [0, 2]])
        np.testing.assert_allclose(qi.squared_routes(x, router, ids),
                                   [[9/16, 1/16], [1/4, 1/4]])

    def test_exact_rare_and_weighted_stratification(self):
        ids, weights = qi.sample(np.array([1., 3.]), 2)
        np.testing.assert_array_equal(ids, [0, 1])
        np.testing.assert_array_equal(weights, [1., 3.])
        ids, weights = qi.sample(np.array([1., 1., 6.]), 2)
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_array_equal(weights, [4., 4.])

    def test_output_loss_is_squared_and_weighted_once(self):
        ref = np.array([[3., 4.], [0., 2.]])
        quant = np.array([[3., 3.], [0., 0.]])
        err, energy = qi.distortion(ref, quant, np.array([.25, .75]))
        self.assertAlmostEqual(err, 3.25)
        self.assertAlmostEqual(energy, 9.25)

    def test_stable_ranking_includes_unseen_experts(self):
        rows = [dict(layer=l, expert=e, score=float(e == 1) * (1+l), count=int(e == 1),
                     sum_p2=float(e == 1), energy=4. * (e == 1))
                for l in (1, 0) for e in (1, 0)]
        layers, experts = qi.rank(rows)
        self.assertEqual([(r["layer"], r["expert"]) for r in experts],
                         [(1, 1), (0, 1), (0, 0), (1, 0)])
        self.assertEqual([r["layer"] for r in layers], [1, 0])
        self.assertAlmostEqual(layers[1]["relative_l2"], .5)

    def test_reject_provenance_mismatch(self):
        meta = dict(layer=0, fit_sha256=qi.FIT_SHA256, ids_sha256="a"*64)
        counts = [2, 0, 1]
        bank = dict(meta, calibration_counts=counts, unseen=[1], source="BF16", captures="BF16",
                    router_sha256="b"*64, format="trellis-h64-circular-v1", table_sha256=qi.TABLE_SHA256,
                    bank_sha256="c"*64)
        for key in ("fit_sha256", "ids_sha256", "calibration_counts", "router_sha256", "bank_sha256"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                qi.check_receipt({**bank, key: "bogus"}, meta, counts, "b"*64, "c"*64)
        qi.check_receipt(bank, meta, counts, "b"*64, "c"*64)

    def test_layer_preserves_teacher_order_and_uses_circular_decoder(self):
        # Two identical scalar tokens, three experts, two selected at equal weight.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"capture").mkdir()
            (root/"banks").mkdir()
            (root/"capture/layer-00.json").write_text(json.dumps({"counts": [2, 0, 2]}))
            bank = np.arange(9, dtype="u1").reshape(3, 3, 1)
            bank.tofile(root/"banks/layer-00.bin")
            gate = np.zeros((3, 1), dtype="<u2")
            bank_hash = sha256(bank).hexdigest()
            receipt = dict(layer=0, calibration_counts=[2, 0, 2], unseen=[1], source="BF16",
                           captures="BF16", router_sha256=sha256(gate).hexdigest(),
                           format="trellis-h64-circular-v1", table_sha256=qi.TABLE_SHA256,
                           bank_sha256=bank_hash)
            (root/"banks/layer-00.json").write_text(json.dumps(receipt))
            x = np.full((2, 1), 0x3f80, dtype="<u2")
            ids = np.array([[0, 2], [2, 0]], dtype="<u2")
            gu = np.tile(np.array([[0x4000], [0x4040]], dtype="<u2"), (3, 1, 1))
            down = np.full((3, 1, 1), 0x3f80, dtype="<u2")
            calls = []

            def decode(payload, width, *, circular):
                self.assertTrue(circular)
                calls.append(payload.ravel().tolist())
                return np.zeros((payload.size, width), dtype="f")

            def hidden(a, g, u):
                return a @ g.T + 10 * (a @ u.T)

            with patch.dict(sys.modules, qwen_three=SimpleNamespace(decode=decode, hidden=hidden)), \
                    patch.multiple(qi, EXPERTS=3, TOP_K=2, SIZE=1, TOKENS=2, WIDTH=1, MID=1,
                                   layer_weights=lambda *_: (gu, down, gate),
                                   read_capture=lambda *_: (x, ids, {"layer": 0})):
                rows, _ = qi.score_layer(SimpleNamespace(root=root, work=root, samples=2),
                                         {}, {"layers": {"0": bank_hash}}, 0)
            self.assertEqual([r["score"] for r in rows], [512., 0., 512.])
            self.assertEqual(calls, [[0, 1], [2], [6, 7], [8]])


if __name__ == "__main__":
    unittest.main()
