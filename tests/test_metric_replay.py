"""Independent synthetic checks for metric replay. No GGUF or private inputs."""

from itertools import product
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import metric_replay as ref
from trellis import decode, transform
sys.path.pop(0)


def setUpModule():
    # The GGUF reader also adds the pinned fork's gguf-py directory on import.
    unittest.addModuleCleanup(sys.path.__setitem__, slice(None), sys.path.copy())
    tools = str(Path(__file__).resolve().parents[1] / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)


class MetricReplayTests(unittest.TestCase):
    def setUp(self):
        # Orthogonal rows in each projection. Rotation makes the left eigenvectors
        # nontrivial. The two discarded rows have within-block correlations.
        rng = np.random.default_rng(42)
        top = np.zeros((2, 192))
        tail = np.zeros_like(top)
        for j in (0, 64, 128):
            top[0, j] = 4
            top[1, j+1] = 3
            tail[0, j+2:j+4] = [1, -1]
            tail[1, j+4:j+6] = [.5, .5]
        self.g = np.linalg.qr(rng.normal(size=(4, 4)))[0] @ np.vstack((top, tail))
        self.errors = rng.normal(size=(3, 4, 64))
        self.errors[:, 1] = self.errors[:, 0]
        self.codes = rng.integers(0, 256, (3, 4, 18), dtype="u1")
        self.codes[:, 1] = self.codes[:, 0]
        full = top.T @ top + tail.T @ tail
        low = top.T @ top + np.diag(np.diag(tail.T @ tail))
        blocks = np.kron(np.eye(3), np.ones((64, 64)))
        self.exact = {}
        for arm, matrix in dict(B=full*blocks, C=low*blocks, D=low*blocks, E=low).items():
            values = []
            for ix in product(range(4), repeat=3):
                e = self.errors[np.arange(3), ix].ravel()
                values.append(float(e @ matrix @ e / 2))
            self.exact[arm] = values

    def test_left_projection(self):
        scores, energy = ref.recompute(self.g, 2, self.errors, self.errors)
        for arm, expected in self.exact.items():
            np.testing.assert_allclose(scores[arm], expected, atol=1e-12, rtol=1e-12)
        self.assertAlmostEqual(energy["retained"], 75.)
        self.assertAlmostEqual(energy["discarded"], 7.5)

    def test_missed_residual_wrong_cross_and_winner(self):
        scores, _ = ref.recompute(self.g, 2, self.errors, self.errors)
        for arm, values in scores.items():
            recorded = self.exact[arm]
            ix = int(np.argmin(recorded))
            result = ref.compare(values, recorded, ix, self.codes, self.g, self.errors)
            self.assertEqual(result["bad_costs"], [])
            self.assertTrue(result["same_index"] and result["same_payload"])
        for arm, bad in (("E", self.exact["D"]), ("C", self.exact["B"]),
                         ("B", np.array(self.exact["B"])*2)):
            result = ref.compare(scores[arm], bad, int(np.argmin(bad)), self.codes, self.g, self.errors)
            self.assertTrue(result["bad_costs"])
        ix = int(np.argmin(scores["E"]))
        result = ref.compare(scores["E"], self.exact["E"], 63-ix, self.codes, self.g, self.errors)
        self.assertFalse(result["same_index"] or result["same_payload"])

    def test_distinct_margin_and_bound(self):
        costs = np.arange(64, dtype=float)
        self.assertEqual(ref.margin(costs, self.codes), 2.)
        self.assertTrue(ref.bound(costs, costs+.75, self.codes)["sufficient"])
        self.assertFalse(ref.bound(costs, costs+1, self.codes)["sufficient"])
        duplicate = np.repeat(self.codes[:, :1], 4, axis=1)
        self.assertIsNone(ref.margin(costs, duplicate))
        self.assertFalse(ref.bound(costs, costs, duplicate)["sufficient"])

    def test_nonfinite_and_bad_dimensions(self):
        for g in (self.g[:, :-1], self.g*np.nan, self.g*0):
            with self.assertRaises(ValueError):
                ref.recompute(g, 2, self.errors, self.errors)

    def test_packed_rows_and_mutations(self):
        import torch
        from quant_amd.candidates import CandidateUnit


        rows = tuple(torch.arange(128, dtype=torch.bfloat16) for _ in range(3))
        codes = self.codes
        codes[:, :, :2] = [0, 60]
        lut = np.arange(4096, dtype="<f4")/4096
        unit = CandidateUnit(rows, (1, 1, 1), codes[:, 0].copy(), np.ones((3, 64)), lut, 2)
        q = decode(codes.reshape(-1, 18), lut)[2].reshape(3, 4, 64)
        error = q - transform(np.arange(128)[None])[:, 64:]
        pin = sha256(codes.tobytes() + error.tobytes()).hexdigest()
        np.testing.assert_array_equal(ref.decode_errors(unit, codes, pin), error)
        with self.assertRaises(ValueError):
            ref.decode_errors(unit, codes, "0"*64)
        codes[0, 3, 0] ^= 1
        with self.assertRaises(ValueError):
            ref.decode_errors(unit, codes, pin)

    def test_end_to_end_synthetic_report(self):
        import torch
        from quant_amd.candidates import CandidateUnit

        rows = (torch.zeros(64, dtype=torch.bfloat16),)*3
        # The discarded [1,-1] mode cancels equal values (1,1) under B.
        # Its residual diagonal instead prefers (0,1) under C.
        table = (np.arange(4096) % 4 - 1).astype("<f4")
        codes = np.full((3, 4, 18), 0x55, dtype="u1")
        codes[:, :, :2] = [0, 60]
        codes[:, :2, 2] = 0xa5
        codes[:, 2:, 2] = 0x95
        unit = CandidateUnit(rows, (0, 0, 0), codes[:, 0].copy(), np.ones((3, 64)), table, 2)
        predictive = codes.copy()
        predictive[:, 1:, 2] = [0x56, 0x57, 0x55]
        # Hand-computed costs. The predictive proposals change only coordinate
        # zero (retained mode with coefficient 4) to 1, 2 or 0 respectively.
        scores = {a: [] for a in "BCDE"}
        for ix in product(range(4), repeat=3):
            changed = sum(j >= 2 for j in ix)
            scores["B"].append(changed / 2)
            scores["C"].append(3 - changed / 2)
            v = [(0, 1, 2, 0)[j] for j in ix]
            scores["D"].append(ix.count(0) + 8 * sum(x*x for x in v))
            scores["E"].append(ix.count(0) + 8 * sum(v)**2)
        families, arms = {}, {}
        for name, bank, pair in (("direct", codes, "BC"), ("predictive", predictive, "DE")):
            err = decode(bank.reshape(-1, 18), table)[2].reshape(3, 4, 64).astype("<f8")
            pin = sha256(bank.tobytes() + err.tobytes()).hexdigest()
            families[name] = dict(codes_hex=bank.tobytes().hex())
            for arm in pair:
                winner = int(np.argmin(scores[arm]))
                arms[arm] = dict(costs=scores[arm], indices=list(np.unravel_index(winner, (4, 4, 4))),
                                 bank_hash=pin, gradient_hash=sha256(self.g.tobytes()).hexdigest())
        record = dict(arms=arms, families=families)
        replay = ref.replay_unit(unit, self.g, record)
        totals = ref.aggregate([replay])
        json.dumps(dict(rows=[replay], totals=totals), allow_nan=False)
        for stats in totals["arms"].values():
            self.assertEqual(stats["costs"], 64)
            self.assertEqual(stats["bad_costs"], 0)
            self.assertEqual(stats["index_mismatches"], 0)
        self.assertGreater(totals["different_bc_costs"], 0)
        self.assertEqual(totals["same_bc_payload"], 0)
        arms["C"]["costs"][45] += 1000
        self.assertEqual(ref.replay_unit(unit, self.g, record)["arms"]["C"]["bad_costs"], [45])
