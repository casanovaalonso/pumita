"""P04 full replay controls with synthetic byte streams and metadata only."""
from contextlib import nullcontext
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
try:
    import base_replay as r
finally:
    sys.path.remove(str(Path(__file__).resolve().parent / "reference"))


def metadata():
    tensors = []
    offset = 4096
    fixed = set(r.base_package._reference()["fixed_q4_0"])
    for layer in range(36):
        for p in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{p}.weight"
            rows, cols = (4096, 12288) if p == "down" else (12288, 4096)
            kind = r.TYPE.Q4_0 if name in fixed else r.TYPE.TRELLIS2
            width = cols//(32 if name in fixed else 64)*18
            data = SimpleNamespace(shape=(rows, width), nbytes=rows*width, dtype=np.dtype("u1"))
            tensors.append(SimpleNamespace(name=name, shape=(cols, rows), tensor_type=kind,
                                           n_elements=cols*rows, n_bytes=rows*width,
                                           data_offset=offset, data=data))
            offset += rows*width
    for kind, count in ((r.TYPE.Q8_0, 146), (r.TYPE.F32, 145)):
        for i in range(count):
            tensors.append(SimpleNamespace(name=f"{kind}-{i}", tensor_type=kind))
    return SimpleNamespace(tensors=tensors, fields={
        "general.architecture": SimpleNamespace(contents=lambda: "qwen3")}), offset


class BaseReplay(unittest.TestCase):
    def test_shader_pins_and_complete_run(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        teacher, out = root/"teacher", root/"result"
        teacher.write_bytes(b"synthetic teacher")
        info = dict(artifacts={"engine_h64.spv": "2"*64, "trellis_encode.spv": "3"*64},
                    table_fp32_sha256="4"*64, sources={})
        report = dict(input_sha256=r.file_digest(teacher), gpu_uuid="a"*32, model_sha256="5"*64,
                      h64_sha256="2"*64, beam_sha256="0"*64, table_sha256="4"*64)
        self.enterContext(patch.object(r.base_package, "open_package",
                                       side_effect=lambda *a: nullcontext((teacher, report))))
        self.enterContext(patch.object(r.compare_trellis, "fingerprints", return_value=info))
        self.enterContext(patch.object(r, "levels", return_value=np.zeros(4096, "<f4")))
        self.enterContext(patch.object(r, "reader_pins", return_value={}))
        device = self.enterContext(patch.object(r, "Device"))
        with self.assertRaisesRegex(ValueError, "Shader"):
            r.run(root, "1"*64, teacher, root, out)
        device.assert_not_called()
        report["beam_sha256"] = "3"*64
        self.enterContext(patch.object(r, "initialize"))
        self.enterContext(patch.object(r.gguf, "GGUFReader"))
        reader, size = metadata()
        tensors = r.directory(reader, size, base=True)
        self.enterContext(patch.object(r, "directory", return_value=tensors))
        self.enterContext(patch.object(r, "matrix", return_value=dict(bytes=4096*12288//64*18)))
        with patch("builtins.print"):
            pin = r.run(root, "1"*64, teacher, root, out)
        self.assertEqual(pin, r.file_digest(out))
        result = json.loads(out.read_bytes())
        self.assertEqual(result["count"], 102)
        self.assertEqual(result["bytes_compared"], 1443889152)
        self.assertNotIn(str(root), str(result))
        self.assertEqual(device.call_args.args[1], "uuid:"+report["gpu_uuid"])
        device.return_value.close.assert_called_once()

    def test_inventory(self):
        reader, size = metadata()
        self.assertEqual(len(r.directory(reader, size, base=True)), 102)
        for key, value in (("shape", (12288, 4096)), ("n_bytes", 1), ("n_elements", 1),
                           ("tensor_type", r.TYPE.Q4_0), ("data_offset", size),
                           ("name", "blk.1.ffn_gate.weight")):
            reader, size = metadata()
            setattr(reader.tensors[0], key, value)
            with self.subTest(field=key), self.assertRaises(ValueError):
                r.directory(reader, size, base=True)
        reader, size = metadata()
        reader.tensors[0].data.shape = reader.tensors[0].data.shape[::-1]
        with self.assertRaises(ValueError):
            r.directory(reader, size, base=True)

    def test_tile_expansion_and_final_byte(self):
        values = np.array([0, 0x8000, 0x3f80, 0xbf80]*48, "<u2")
        expected = np.tile([0., -0., 1., -1.], 16).astype("<f4")
        calls = []

        def encode(dev, x):
            self.assertEqual(dev, "mock")
            np.testing.assert_array_equal(x.view("u4"), np.tile(expected, (len(x), 1)).view("u4"))
            calls.append(len(x))
            return np.full((len(x), 18), len(x), "u1")

        data = bytes([2])*36+bytes([1])*18
        with patch.object(r, "encode", side_effect=encode), patch.object(r, "TILE", 128):
            def replay(source, target):
                return r.matrix(BytesIO(source), BytesIO(target), "mock", "ffn", 3, 64)
            result = replay(values.tobytes(), data)
            self.assertEqual(calls, [2, 1])
            self.assertEqual(result["bytes"], 54)
            self.assertEqual(result["python_sha256"], r.sha256(data).hexdigest())
            self.assertEqual(result["base_sha256"], result["python_sha256"])
            for src, dst in ((values.tobytes(), data[:-1]+b"z"), (values.tobytes()[:-1], data),
                             (values.tobytes(), data[:-1]), (b"\x80\x7f"+values.tobytes()[2:], data)):
                with self.assertRaises(ValueError):
                    replay(src, dst)

    def test_mismatch_before_gpu_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(r, "Device") as device:
            root = Path(tmp)
            teacher, out = root/"teacher", root/"result"
            teacher.write_bytes(b"synthetic teacher")
            report = {"input_sha256": "1"*64}
            with patch.object(r.base_package, "open_package", return_value=nullcontext((root, report))):
                with self.assertRaisesRegex(ValueError, "BF16"):
                    r.run(root, "1"*64, teacher, root, out)
                self.assertFalse(out.exists())
                out.write_bytes(b"old")
                with self.assertRaises(FileExistsError):
                    r.run(root, "1"*64, teacher, root, out)
                self.assertEqual(out.read_bytes(), b"old")
            device.assert_not_called()
