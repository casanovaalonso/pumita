"""File contract checks using the patched GGUF reader and a CPU test double."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import numpy as np
import quantize as cli


class Conversion(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "in.gguf"
        self.output = Path(temp.name) / "out.gguf"
        writer = cli.gguf.GGUFWriter(self.source, "granitemoe")
        writer.add_string("general.name", "test")
        writer.add_tensor("blk.0.ffn_gate_inp.weight", np.arange(128, dtype="f4").reshape(2, 64))
        writer.add_tensor("blk.0.ffn_down_exps.weight", np.ones((1, 2, 4, 64), "f2"))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    def convert(self, encoder):
        with patch.dict(cli.os.environ, QWEN_NANO_DLL="unused"), patch.object(
                cli, "init_device", return_value=MagicMock()), patch.object(cli, "encode", encoder):
            cli.convert(self.source, self.output)

    def test_metadata_router_and_shape(self):
        self.convert(lambda device, w, table, gram: np.ones((len(w), 18), "u1"))
        reader = cli.gguf.GGUFReader(self.output)
        self.assertEqual(reader.fields["general.name"].contents(), "test")
        router, experts = reader.tensors
        np.testing.assert_array_equal(router.data.ravel(), np.arange(128))
        self.assertEqual(tuple(experts.shape), (64, 4, 2, 1))
        self.assertEqual(experts.tensor_type, cli.TYPE.TRELLIS2)
        self.assertEqual(experts.data.nbytes, 144)
        del reader, router, experts

    def test_failure_leaves_no_output(self):
        with self.assertRaises(RuntimeError):
            self.convert(MagicMock(side_effect=RuntimeError("GPU error")))
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_refuse_overwrite(self):
        self.output.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            cli.convert(self.source, self.output)
        self.assertEqual(self.output.read_bytes(), b"existing")
