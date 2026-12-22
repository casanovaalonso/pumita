"""File contract checks using the patched GGUF reader and a CPU test double."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import numpy as np
import quantize as cli


class Conversion(unittest.TestCase):
    def test_qwen4_routed_and_shared(self):
        source = self.source.parent / "moe.gguf"
        writer = cli.gguf.GGUFWriter(source, "qwen4exp")
        for name, kind, shape in [
                ("blk.0.ffn_gate_exps.weight", cli.TYPE.Q4_K, (2, 4, 144)),
                ("blk.0.ffn_down_shexp.weight", cli.TYPE.Q6_K, (4, 210))]:
            writer.add_tensor(name, np.zeros(shape, dtype="u1"), raw_dtype=kind)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        reader = cli.gguf.GGUFReader(source)
        targets = cli.select(reader)
        self.assertEqual(list(targets.values()), [(2, 4, 72), (4, 72)])
        for t in reader.tensors:
            data = cli.gguf.dequantize(t.data, t.tensor_type)
            self.assertEqual(data.shape[-1], 256)
            self.assertTrue(np.isfinite(data).all())

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "in.gguf"
        self.output = Path(temp.name) / "out.gguf"
        writer = cli.gguf.GGUFWriter(self.source, "granitemoe")
        writer.add_string("general.name", "test")
        writer.add_token_list(["a", "b", "c"])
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

    def test_audit_catches_modified_router_and_invalid_scale(self):
        from evaluation.moe_audit import audit
        self.convert(lambda device, w, table, gram: np.ones((len(w), 18), "u1"))
        result = audit(self.source, self.output)
        self.assertEqual((result["converted"], result["unchanged"]), (1, 1))
        router, experts = cli.gguf.GGUFReader(self.output).tensors
        offsets = (router.data_offset, experts.data_offset)
        del router, experts
        with self.output.open("r+b") as f:
            f.seek(offsets[0])
            f.write(b"\x01")
        with self.assertRaisesRegex(ValueError, "unchanged"):
            audit(self.source, self.output)
        with self.output.open("r+b") as f:
            f.seek(offsets[1])
            f.write(b"\x00\x00")
        with self.assertRaisesRegex(ValueError, "Invalid scale"):
            audit(self.source, self.output)

    def test_refuse_overwrite(self):
        self.output.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            cli.convert(self.source, self.output)
        self.assertEqual(self.output.read_bytes(), b"existing")
