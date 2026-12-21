import tempfile
import unittest
from pathlib import Path

import test_extract


class MetadataTest(unittest.TestCase):
    def test_index_offsets_and_byte_order(self):
        fixture = test_extract.TestExtractLayer()
        fixture.setUp()
        with tempfile.TemporaryDirectory() as td:
            fixture._run(out=Path(td))
            import json
            index = json.loads((Path(td) / "l5" / "index.json").read_text())
            self.assertEqual(index["index_version"], 1)
            self.assertEqual(index["byte_order"], "little")
            for tensor in index["tensors"]:
                self.assertEqual(tensor["file_offsets"], [0, tensor["bytes"]])
                self.assertIn(tensor["byte_order"], ("little", "not_applicable"))
                self.assertEqual(tensor["spine_absolute_offsets"],
                                 [index["spine_data_base"] + n for n in tensor["spine_offsets"]])

class RotationMetadataTest(unittest.TestCase):
    def test_float_export_little_endian(self):
        import struct
        import torch
        from tools.export_rotations import _write_f32, _read_f32
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "A.f32.bin"
            info = _write_f32(p, torch.tensor([1.0, -2.0]))
            self.assertEqual(p.read_bytes(), struct.pack("<ff", 1.0, -2.0))
            self.assertEqual(info["file_offsets"], [0, 8])
            self.assertEqual(info["byte_order"], "little")
            self.assertTrue(torch.equal(_read_f32(p, [2]), torch.tensor([1.0, -2.0])))
