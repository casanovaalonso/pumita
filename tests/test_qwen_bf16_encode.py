"""CPU-only checks of teacher routing, bank integrity and layer resumption."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_bf16_encode as enc


class LayerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inv = dict(revision=enc.REVISION, index_sha256="b"*64)
        self.inputs = np.array([[0x3f80, 0xc000], [0, 0x3f00], [0x4000, 0x4040]], "<u2")
        self.ids = np.array([range(8), range(1, 9), range(2, 10)], "<u2")
        self.meta = dict(layer=3, tokens=3, **self.inv, fit_sha256=enc.FIT_SHA256)
        sizes = patch.multiple(enc, TOKENS=3, WIDTH=2, EXPERTS=11, SIZE=18)
        sizes.start()
        self.addCleanup(sizes.stop)

    def capture(self, **updates):
        self.inputs.tofile(self.root/"layer-03.bf16")
        self.ids.tofile(self.root/"layer-03.ids")
        record = dict(self.meta, inputs_sha256=sha256(self.inputs).hexdigest(),
                      ids_sha256=sha256(self.ids).hexdigest())
        record.update(updates)
        (self.root/"layer-03.json").write_text(json.dumps(record))
        return enc.read_capture(self.root, self.inv, 3)

    def test_exact_bf16_and_teacher_order(self):
        x, ids, _ = self.capture()
        np.testing.assert_array_equal(enc.bf16(x), [[1., -2.], [0., .5], [2., 3.]])
        groups = enc.routed_rows(ids)
        np.testing.assert_array_equal(groups[0], [0])
        np.testing.assert_array_equal(groups[2], [0, 1, 2])
        np.testing.assert_array_equal(groups[8], [1, 2])
        self.assertEqual(len(groups[10]), 0)

    def test_wrong_capture_provenance(self):
        for key in ("layer", "tokens", "fit_sha256", "revision", "index_sha256",
                    "inputs_sha256", "ids_sha256"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.capture(**{key: "x"})

    def test_conflicting_layer_ids_are_ambiguous(self):
        self.capture()
        path = self.root/"layer-03.json"
        path.write_text('{"layer":4,' + path.read_text()[1:])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            enc.read_capture(self.root, self.inv, 3)

    def test_reject_malformed_capture_even_with_matching_hashes(self):
        self.ids[0, 0] = 7
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.capture()
        self.ids[0, 0] = 11
        with self.assertRaisesRegex(ValueError, "range"):
            self.capture()
        self.ids[0, 0] = 0
        self.inputs[1, 0] = 0xffc0
        with self.assertRaisesRegex(ValueError, "finite"):
            self.capture()
        self.inputs = self.inputs[:-1]
        with self.assertRaisesRegex(ValueError, "size"):
            self.capture()

    def test_resume_requires_matching_receipt_and_intact_bytes(self):
        out = self.root/"out"
        out.mkdir()
        meta = dict(self.meta, encoder_sha256="e"*64)
        bank = np.zeros((11, 3, 18), "u1")
        bank[:, :, 0] = 1
        self.assertIsNone(enc.resume(out, meta))
        enc.publish(out, meta, bank)
        self.assertEqual(enc.resume(out, meta)["bank_sha256"], sha256(bank).hexdigest())
        with self.assertRaisesRegex(ValueError, "encoder_sha256"):
            enc.resume(out, dict(meta, encoder_sha256="a"*64))
        bank[-1, -1, -1] = 42
        bank.tofile(out/"layer-03.bin")
        with self.assertRaisesRegex(ValueError, "hash"):
            enc.resume(out, meta)

    def test_invalid_fp16_never_published(self):
        bank = np.zeros((11, 3, 18), "u1")
        bank[:, :, 0] = 1
        for bits in (0, 0x68d6, 0x7bff, 0x7c00, 0x7fff, 0x8001):
            bank[-1, -1, :2] = [bits & 255, bits >> 8]
            with self.subTest(bits=bits), self.assertRaisesRegex(ValueError, "scale"):
                enc.publish(self.root, self.meta, bank)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_resume_interrupted_publication(self):
        bank = np.zeros((11, 3, 18), "u1")
        bank[:, :, 0] = 1
        path = self.root/"layer-03.bin"
        bank.tofile(path)
        self.assertIsNone(enc.resume(self.root, self.meta))
        with self.assertRaisesRegex(ValueError, "hash"):
            enc.publish(self.root, self.meta, bank+1)
        self.assertEqual(path.read_bytes(), bank.tobytes())
        self.assertFalse((self.root/"layer-03.json").exists())
        enc.publish(self.root, self.meta, bank)
        self.assertEqual(enc.resume(self.root, self.meta)["bank_bytes"], 594)


if __name__ == "__main__":
    unittest.main()
