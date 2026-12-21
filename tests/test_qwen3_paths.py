"""A clean checkout must never silently use the developer's reader or Vulkan DLL."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class QwenPaths(unittest.TestCase):
    def run_isolated(self, reader, code):
        project = Path(__file__).resolve().parents[1]
        env = dict(os.environ, QWEN_LLAMA_SOURCE=str(reader),
                   QWEN_LLAMA_BUILD=str(reader / "compiled"),
                   QWEN_NANO_DLL=str(reader / "test build/nano_vulkan.dll"))
        return subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=project / "tools",
            env=env, capture_output=True, text=True, timeout=30)

    def test_explicit_reader_table_and_dll(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader = Path(tmp) / "separate reader"
            package = reader / "gguf-py/gguf"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("fixture = True\n")
            table = reader / "ggml/src/trellis2-table.inc"
            table.parent.mkdir(parents=True)
            table.write_text("// fixture\n" + "0.25f,\n" * 4096)
            result = self.run_isolated(reader, """
from pathlib import Path
from unittest.mock import patch
import os
import qwen3_trellis as t
assert t.gguf.fixture and (t.levels() == .25).all()
assert t.LLAMA_BUILD == Path(os.environ["QWEN_LLAMA_BUILD"])
with patch.object(t, "Device") as device:
    t.init_device()
    assert Path(device.call_args.kwargs["dll"]) == Path(os.environ["QWEN_NANO_DLL"])
""")
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_explicit_reader_is_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_isolated(Path(tmp), "import qwen3_trellis")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("QWEN_LLAMA_SOURCE", result.stderr)
