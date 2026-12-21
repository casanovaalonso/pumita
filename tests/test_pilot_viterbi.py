"""Synthetic CPU controls for the pinned pilot Viterbi comparison."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import pilot_viterbi as pilot
sys.path.pop(0)


class PilotViterbi(unittest.TestCase):
    def test_accumulator_tie_is_not_proof(self):
        self.d[-1] = 1e-25
        self.cpu = pilot.candidates._encode(self.x, self.d, self.scale, self.table, None)
        actual = self.cpu.copy()
        actual[1, -1] ^= 128
        row = self.compare(actual)[1]
        self.assertEqual(row["optimum"], row["vulkan_cost"])
        self.assertFalse(row["cost_equal"] or row["verified"] or row["proved_tie"])

    def test_shader_from_dll_and_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dll = root/"test.dll"
            shader = root/"trellis_viterbi.spv"
            dll.write_bytes(b"synthetic\0" + (root/"smoke.spv").as_posix().encode() + b"\0")
            shader.write_bytes(b"fixture")
            binaries = pilot.binaries(dll)
            self.assertEqual(binaries["trellis_viterbi.spv"], pilot.file_digest(shader))
            shader.write_bytes(b"changed")
            self.assertNotEqual(binaries, pilot.binaries(dll))
            dll.write_bytes(b"unknown")
            with self.assertRaises(ValueError):
                pilot.binaries(dll)

    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.standard_normal((3, 64)).astype("<f4")
        self.table = rng.standard_normal(4096).astype("<f4")
        self.d = np.ones(64, "<f4")
        self.d[-1] = 0.
        self.scale = np.float16(.5)
        self.cpu = pilot.candidates._encode(self.x, self.d, self.scale, self.table, None)

    def compare(self, actual):
        return pilot.compare(self.x, self.d, self.scale, self.table, self.cpu, actual)

    def test_exact_and_tied(self):
        actual = self.cpu.copy()
        actual[0, -1] ^= 64
        tied, exact, _ = self.compare(actual)
        self.assertTrue(tied["verified"] and tied["proved_tie"])
        self.assertTrue(tied["scale_equal"] and tied["cost_equal"])
        self.assertFalse(tied["path_equal"])
        self.assertTrue(exact["verified"] and exact["path_equal"])
        self.assertFalse(exact["proved_tie"])

    def test_reject_bad_scale_and_nonoptimal_path(self):
        actual = self.cpu.copy()
        actual[0, 0] ^= 1
        actual[1, 2] ^= 1
        scale, path, _ = self.compare(actual)
        self.assertTrue(scale["path_equal"])
        self.assertFalse(scale["scale_equal"] or scale["verified"])
        self.assertTrue(path["scale_equal"])
        self.assertFalse(path["path_equal"] or path["cost_equal"] or path["verified"])
        self.cpu = actual
        with self.assertRaises(AssertionError):
            self.compare(actual)

    def test_near_tie_is_not_tie(self):
        self.d[-1] = 1e-8
        self.cpu = pilot.candidates._encode(self.x, self.d, self.scale, self.table, None)
        actual = self.cpu.copy()
        actual[0, -1] ^= 64
        first = self.compare(actual)[0]
        self.assertTrue(first["cost_close"])
        self.assertFalse(first["cost_equal"] or first["proved_tie"] or first["verified"])

    def test_fail_closed_before_gpu(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot, "certify_device") as gpu:
            p = Path(tmp)
            args = dict(view=p, mask=p, mask_sha256="b"*64, capture=p, index_sha256="a"*64,
                        teacher=p, parent=p, out=p/"out.json", gpu="auto")
            with patch.object(pilot, "load_view", return_value={}), \
                    patch.object(pilot, "load_capture", side_effect=ValueError("index")) as load:
                with self.assertRaisesRegex(ValueError, "index"):
                    pilot.run(**args)
                self.assertEqual(load.call_args.kwargs["index_sha256"], args["index_sha256"])
                self.assertEqual(load.call_args.kwargs["mask_sha256"], args["mask_sha256"])
            args["out"].write_bytes(b"old")
            with self.assertRaises(FileExistsError):
                pilot.run(**args)
            self.assertEqual(args["out"].read_bytes(), b"old")
            gpu.assert_not_called()

    def test_all_four_families_cpu_standin(self):
        rng = np.random.default_rng(16)
        rows = tuple(torch.tensor(rng.standard_normal(w), dtype=torch.bfloat16)
                     for w in (128, 128, 192))
        unit = pilot.candidates.CandidateUnit(rows, (1, 1, 2), self.cpu,
                                               np.tile(self.d, (3, 1)), self.table, 8)
        g, x = rng.standard_normal((2, 16, 192))
        cpu = pilot.build_families(unit, g, x, 11)
        fake = object()
        encode = pilot.candidates._encode

        def replay(device, targets, diagonal, scales):
            self.assertIs(device, fake)
            return encode(targets, diagonal, scales[0], self.table, None)

        with patch("qwen3_ldlq.viterbi", side_effect=replay) as calls:
            results = pilot.contrast(unit, g, x, cpu, fake)
        self.assertEqual(calls.call_count, 12)
        self.assertEqual(len(results), 36)
        self.assertTrue(all(row["verified"] and row["cost_equal"] for row in results))
