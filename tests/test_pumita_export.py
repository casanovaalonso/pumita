"""CPU-only bridge tests, with optional real companion-converter integration."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pumita.exporters.caldera import export

CALDERA = Path(os.environ.get("PUMITA_TEST_CALDERA", ROOT.parent / "caldera"))


class BridgeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.converter = self.root / "tools/convert/pumita_moe.py"
        self.converter.parent.mkdir(parents=True)
        self.converter.write_text("# synthetic converter", encoding="utf-8")
        self.base, self.table, self.out = (self.root / p for p in ("base.basalt", "table.bin", "new.basalt"))
        for path in (self.base, self.table, self.root / "manifest.json"):
            path.write_bytes(b"fixture")
        validator = mock.patch("pumita.exporters.caldera.verify_export",
                               return_value={"spec": {}, "table_sha256": hashlib.sha256(b"fixture").hexdigest()})
        validator.start()
        self.addCleanup(validator.stop)

    def invoke(self):
        return export(self.root, self.out, caldera=self.root, base=self.base, table=self.table)

    def test_subprocess_arguments_and_success(self):
        def run(argv, **kwargs):
            self.assertEqual(argv[0], sys.executable)
            self.assertEqual(Path(argv[1]), self.converter.resolve())
            self.assertEqual(argv[2], "--publishable")
            self.assertEqual(
                dict(zip(argv[3::2], argv[4::2])),
                {
                    "--source": str(self.root.resolve()),
                    "--out": str(self.out.resolve()),
                    "--base": str(self.base.resolve()),
                    "--table": str(self.table.resolve()),
                },
            )
            self.assertEqual(kwargs, dict(capture_output=True, text=True))
            self.out.write_bytes(b"synthetic result")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with mock.patch("pumita.exporters.caldera.subprocess.run", side_effect=run):
            self.assertEqual(self.invoke(), self.out)

    def test_missing_converter_input_and_existing_output(self):
        self.converter.unlink()
        with self.assertRaises(FileNotFoundError):
            self.invoke()
        self.converter.write_text("# converter", encoding="utf-8")
        self.out.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.assertEqual(self.out.read_bytes(), b"keep")

    def test_converter_failure_propagates_and_missing_output_refused(self):
        with mock.patch(
            "pumita.exporters.caldera.subprocess.run",
            return_value=subprocess.CompletedProcess([], 2, "", "wrong table"),
        ):
            with self.assertRaisesRegex(ValueError, "wrong table"):
                self.invoke()
        with mock.patch(
            "pumita.exporters.caldera.subprocess.run", return_value=subprocess.CompletedProcess([], 0, "", "")
        ):
            with self.assertRaisesRegex(RuntimeError, "without an output"):
                self.invoke()


@unittest.skipUnless(
    (CALDERA / "tools/convert/pumita_moe.py").is_file(),
    "set PUMITA_TEST_CALDERA to the companion Caldera checkout",
)
class RealConverterTest(unittest.TestCase):
    def test_actual_subprocess_preserves_dense_and_writes_h64_v7(self):
        # Native projection dimensions; only the number of layers/experts is
        # reduced. These synthetic dense sections are never used for inference.
        sys.path.insert(0, str(CALDERA / "tools"))
        from model_file import ModelFile, ModelWriter

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            table = ROOT / "formats/trellis-h64-v1/levels.f32le"
            raw = (b"\x00\x3c" + bytes(16)) * (2048 * 512 // 64)
            (root / "matrix.bin").write_bytes(raw)
            matrix = dict(
                codec="h64", path="matrix.bin", bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()
            )
            manifest = dict(
                format="pumita-moe-v1",
                table_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
                spec=dict(layers=1, experts=2, width=2048, mid=512, top_k=1),
                experts=[
                    dict(layer=0, expert=e, matrices={r: matrix for r in ("gate", "up", "down")})
                    for e in range(2)
                ],
            )
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            base, out = root / "base.basalt", root / "result.basalt"
            writer = ModelWriter(str(base))
            meta = dict(
                gguf_kv={
                    "general.architecture": "qwen4exp",
                    "qwen4exp.block_count": 1,
                    "qwen4exp.expert_count": 2,
                    "qwen4exp.embedding_length": 2048,
                    "qwen4exp.expert_feed_forward_length": 512,
                    "qwen4exp.expert_used_count": 1,
                },
                tensors={"token_embd.weight": {}, "per_layer_token_embd.weight": {}},
            )
            writer.add_bytes("meta", json.dumps(meta).encode())
            names = (
                "experts.layout",
                "experts",
                "dense",
                "dense.index",
                "gguf",
                "hc_fp8",
                "head_i8",
                "dense_i8",
                "tokenizer/tokenizer.json",
                "tokenizer/token_type.json",
                "tokenizer/vocab.json",
                "tokenizer/merges.txt",
                "mtp/experts",
            )
            for name in names:
                writer.add_bytes(name, ("synthetic " + name).encode())
            writer.close()
            self.assertEqual(export(root, out, caldera=CALDERA, base=base, table=table,
                                    experimental=True), out)
            original, result = ModelFile(str(base)), ModelFile(str(out))
            self.assertEqual(set(original.names()), set(result.names()))
            self.assertTrue(all(result.verify(n) for n in result.names()))
            for name in names:
                if name not in ("experts", "experts.layout"):
                    self.assertEqual(original.read(name), result.read(name))
            self.assertEqual(result.read("experts"), raw * 6)
            self.assertIn(b"# experts v7:", result.read("experts.layout"))
            self.assertFalse(list(root.glob("*.partial")))


if __name__ == "__main__":
    unittest.main()
