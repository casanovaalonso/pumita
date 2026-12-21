"""Offline integration with a temporary copy of the local T1 bank."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from test_extract import FakeResponse, ROOT, extract


class TestLocalLayer(unittest.TestCase):
    @unittest.skipUnless((ROOT / "data/l5/experts_layer_05.bin").is_file(),
                         "requires the local layer 5 bank")
    def test_extract_from_pinned_ranges(self):
        data = ROOT / "data/l5"
        pinned = ROOT / "refs/hf-pinned"
        bank = "experts_layer_05.bin"
        for name in ("manifest.json", "params.json"):
            self.assertEqual(json.loads((data / name).read_bytes()),
                             json.loads((pinned / name).read_bytes()))
        manifest = json.loads((pinned / "manifest.json").read_bytes())
        total = manifest["files"]["spine.safetensors"]["bytes"]
        head = (ROOT / "refs/spine_head.bin").read_bytes()
        base = 8 + int.from_bytes(head[:8], "little")
        header = json.loads((pinned / "spine_header.json").read_bytes())
        self.assertEqual(json.loads(head[8:base]), header)
        legacy = json.loads((data / "index.json").read_bytes())
        self.assertEqual(legacy["root"], extract.DEFAULT_ROOT)
        self.assertEqual(legacy["spine_data_base"], base)
        pins = json.loads(Path(__file__).with_name("t5_inputs.json").read_bytes())["data"]
        for entry in legacy["tensors"]:
            name = entry["name"]
            offsets = header[name]["data_offsets"]
            self.assertEqual(entry["spine_absolute_offsets"], [base + x for x in offsets])
            self.assertEqual(extract._sha256_file(data / name), pins[name])
        original = {t["name"]: t["sha256"] for t in legacy["tensors"]}
        ranges = {}
        for suffix, dtype, shape in extract.BLOCK_TENSORS:
            name = "layers.5." + suffix
            start, end = header[name]["data_offsets"]
            ranges[base + start, base + end - 1] = name

        def fetch(url, headers, timeout):
            name = url.rsplit("/", 1)[1]
            self.assertNotEqual(name, bank, "must not request the bank")
            if name != "spine.safetensors":
                self.assertIn(name, ("manifest.json", "params.json", "codebooks.pt"))
                return FakeResponse(200, {}, (pinned / name).read_bytes())
            start, end = map(int, headers["Range"].split("=")[1].split("-"))
            body = (head[start:end + 1] if end < base
                    else (data / ranges.pop((start, end))).read_bytes())
            return FakeResponse(206, {"Content-Range": f"bytes {start}-{end}/{total}"}, body)

        with tempfile.TemporaryDirectory() as td:
            layer = Path(td) / "l5"
            layer.mkdir()
            shutil.copyfile(data / bank, layer / bank)
            index = extract.extract_layer(legacy["root"], [5], fetch=fetch, out=td)[5]
            self.assertTrue(index["bank_reused"])
            self.assertFalse(ranges)
            self.assertEqual(len(index["tensors"]), 9)
            for entry in index["tensors"]:
                self.assertEqual(entry["sha256"], original[entry["name"]])
                self.assertEqual(extract._sha256_file(layer / entry["file"]), entry["sha256"])
