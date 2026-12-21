"""Exercise the cross-check with synthetic binaries and no Vulkan calls."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import json

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import compare_trellis as c
sys.path.pop(0)


class CompareTrellis(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        release = self.root/"Release"
        release.mkdir()
        self.table = np.arange(4096, dtype="<f4")
        self.enterContext(patch.object(c, "LEVEL_HASH", c.sha256(self.table.tobytes()).hexdigest()))
        self.exe = release/"gguf_trellis_gpu.exe"
        self.dll = release/"nano_vulkan.dll"
        self.dll.write_bytes(b"synthetic\0"+(self.root/"smoke.spv").as_posix().encode()+b"\0")
        self.exe.write_bytes(b"nano_vulkan.dll\0"+self.table.tobytes())
        for name in c.SHADERS:
            (self.root/name).write_bytes(b"\x03\x02\x23\x07"+name.encode())
        self.gpu = "uuid:"+"a"*32
        self.payload = {w: (b"\x00\x3c"+bytes(range(16)))*(2*w//64) for w in (4096, 12288)}
        self.lines = "".join(f"{w} {v.hex()}\n" for w, v in self.payload.items())
        self.native = self.enterContext(patch.object(c, "native_output", return_value=self.lines))
        self.python = self.enterContext(patch.object(c, "python_output", return_value=self.payload))
        self.enterContext(patch.object(c, "levels", return_value=self.table))

    def test_exact(self):
        report = c.compare(self.root, self.gpu)
        self.assertEqual(report["bytes_compared"], 9216)
        self.assertNotIn(str(self.root), json.dumps(report))
        self.native.assert_called_once_with(self.exe, self.gpu)
        self.python.assert_called_once_with(self.dll, self.gpu, self.table)
        self.assertEqual(c.weights(4096).shape, (2, 4096))
        self.assertFalse((c.weights(12288).view("<u4") & 65535).any())

    def test_reject_byte_and_coverage(self):
        for changed in (self.lines[:-3]+"ff\n", self.lines.splitlines()[1], self.lines*2):
            self.native.return_value = changed
            with self.assertRaises(ValueError):
                c.compare(self.root, self.gpu)

    def test_mismatch_and_drift(self):
        with self.assertRaises(ValueError):
            c.compare(self.root, "auto")
        self.native.assert_not_called()
        def mutate(*args):
            self.dll.write_bytes(self.dll.read_bytes()+b"change")
            return self.lines
        self.native.side_effect = mutate
        with self.assertRaises(ValueError):
            c.compare(self.root, self.gpu)
        self.native.reset_mock()
        self.exe.write_bytes(b"nano_vulkan.dll\0bad table")
        with self.assertRaises(ValueError):
            c.compare(self.root, self.gpu)
        self.native.assert_not_called()

    def test_shader_directory_mismatch(self):
        self.dll.write_bytes((self.root/"other/smoke.spv").as_posix().encode()+b"\0")
        with self.assertRaises(ValueError):
            c.compare(self.root, self.gpu)
        self.native.assert_not_called()
