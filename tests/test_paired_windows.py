"""Synthetic, CPU-only checks of the development D/E comparison."""
import json
import math
from pathlib import Path
from subprocess import run as run_child
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluation import paired_windows as pw
from evaluation import windows as w
from evaluation.manifest import file_digest

if __package__:
    from .test_eval_windows import synthetic, trace
else:
    from test_eval_windows import synthetic, trace


class PairedWindowsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "run"
        self.view = synthetic()
        self.calls = []
        self.files = {name: self.root / name for name in ("bf16", "d", "e", "a0", "reader")}
        for name, path in self.files.items():
            path.write_bytes(name.encode())
        self.hashes = {k: file_digest(v) for k, v in self.files.items()}
        self.pins = dict(d=self.files["d"], d_sha256=self.hashes["d"],
                         e=self.files["e"], e_sha256=self.hashes["e"])
        self.enterContext(patch.object(w, "_load_view", return_value=self.view))
        self.enterContext(patch.object(w, "_reader", side_effect=self.reader))
        self.vocab = self.enterContext(patch.object(w, "_vocabulary", return_value=(2, "f"*64)))
        self.enterContext(patch.object(w.subprocess, "run", side_effect=self.generate))
        self.fault = None

    def reader(self, build, gpu, *, include_a0):
        keys = ["bf16", "reader"] + (["a0"] if include_a0 else [])
        return w.Reader({k: self.files[k] for k in keys}, {k: self.hashes[k] for k in keys},
                        "Vulkan0", "pci:fake", 2, "f"*64, {"adapter": "synthetic"})

    def generate(self, args, *, stdout, **kwargs):
        exe, path, layers, device, identity, tokens, output, flag, count = args
        n = int(count)
        self.assertEqual((exe, device, identity, flag), (self.files["reader"], "Vulkan0", "pci:fake", "--batch"))
        name = path.name
        self.calls.append((name, int(layers), n))
        ids = np.fromfile(tokens, "<i4").reshape(n, 256)
        logits = np.zeros((n, 127, 2), "<f4")
        logits[:, :, 1] = {"bf16": 0, "d": 2, "e": 1, "a0": -1}[path.read_text()]
        fault = self.fault if name == "e" else None
        if fault == "nan":
            logits[0, 0, 0] = np.nan
        lines = trace(int(layers), n, ids, logits)
        if fault == "device":
            lines = lines.replace("pci:fake", "pci:other")
        if fault == "digest":
            logits[0, 0, 0] += 1
        if fault in ("reader", "d", "e"):
            self.files[fault].write_bytes(b"changed")
        stdout.write(lines.encode())
        logits.tofile(output)

    def measure(self, **kw):
        return pw.run(self.root/"view", self.out, **(dict(self.pins, diagnostic=True) | kw))

    def test_diagnostic(self):
        result = self.measure()
        self.assertEqual(self.calls, [("bf16", 34, 4), ("d", 37, 4), ("e", 37, 4)])
        self.assertEqual(set(result["pairs"]), {"bf16_to_d", "bf16_to_e"})
        runtime = json.loads((self.out/"runtime.json").read_bytes())
        self.assertEqual(result["runtime_sha256"], file_digest(self.out/"runtime.json"))
        self.assertNotIn("a0", runtime["input_hashes"])
        self.assertEqual(runtime["split"], "dev")
        self.assertEqual(runtime["study"], result["study"])
        self.assertIs(result["study"]["confirmatory"], False)
        self.assertEqual(result["study"]["budget_equality"], "not_assessed")
        self.assertEqual(runtime["identity"], "pci:fake")
        records = json.loads((self.out/"0000"/"records.json").read_bytes())
        for name, scale in (("d", 2), ("e", 1)):
            self.assertEqual(runtime["input_hashes"][name], self.hashes[name])
            pair = f"bf16_to_{name}"
            self.assertEqual(result["pairs"][pair]["count"], 508)
            self.assertAlmostEqual(result["pairs"][pair]["mean_kl"], math.log(math.cosh(scale/2)), places=12)
            self.assertEqual([r["doc_id"] for r in records[pair]], ["d0", "d1", "d2", "d3"])
            for record in records[pair]:
                self.assertEqual(record["teacher_model_sha256"], self.hashes["bf16"])
                self.assertEqual(record["candidate_model_sha256"], self.hashes[name])
        self.assertEqual(json.loads((self.out/"scores.json").read_bytes()), result)
        with self.assertRaises(FileExistsError):
            self.measure()

    def test_full_with_control(self):
        result = self.measure(diagnostic=False, batch=15, include_a0=True)
        self.assertEqual(len(self.calls), 18*4)
        self.assertEqual(self.calls[-4:], [("bf16", 34, 1), ("d", 37, 1), ("e", 37, 1), ("a0", 37, 1)])
        self.assertEqual(set(result["pairs"]), {"bf16_to_d", "bf16_to_e", "bf16_to_a0"})
        self.assertEqual({p["count"] for p in result["pairs"].values()}, {32512})
        self.assertFalse(list(self.out.rglob("*.bin")))

    def test_identical_candidates_are_disclosed(self):
        self.files["e"].write_bytes(b"d")
        result = self.measure(e_sha256=self.hashes["d"])
        self.assertTrue(result["study"]["identical_candidates"])
        self.assertEqual(result["pairs"]["bf16_to_d"], result["pairs"]["bf16_to_e"])

    def test_untrusted_candidates_and_view(self):
        for i, kw in enumerate((dict(d_sha256=None), dict(e_sha256="A"*64),
                                dict(e_sha256=self.hashes["d"]), dict(d_sha256=self.hashes["e"]),
                                dict(diagnostic="test"), dict(include_a0=1))):
            self.out = self.root/f"bad-{i}"
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.measure(**kw)
        self.out = self.root/"vocab"
        self.vocab.side_effect = [(2, "f"*64), (2, "0"*64)]
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.measure()
        self.view["test"] = []
        self.out = self.root/"test"
        with self.assertRaises(ValueError):
            self.measure()
        self.assertEqual(self.calls, [])

    def test_tampering_aborts_without_publication(self):
        for self.fault in ("device", "digest", "nan", "reader", "d", "e"):
            self.out = self.root/f"bad-{self.fault}"
            error = PermissionError if self.fault in ("d", "e") else ValueError
            with self.subTest(fault=self.fault), self.assertRaises(error):
                self.measure()
            self.assertFalse((self.out/"scores.json").exists())
            self.assertFalse(list(self.out.rglob("*.bin")))
            if self.fault in self.files:
                self.files[self.fault].write_bytes(self.fault.encode())

    def test_candidate_sharing_from_first_pin_through_publication(self):
        # A separate process opens each input for read-only mmap, like the fork.
        # Close its own map before attempting writes, so it cannot mask missing guards.
        probe = """
import mmap, pathlib, sys
for arg in sys.argv[1:]:
    path = pathlib.Path(arg)
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as view:
        assert view[:] == path.name.encode()
    replacement = path.with_suffix('.other')
    replacement.write_bytes(b'changed')
    for action in (lambda: path.write_bytes(b'changed'), lambda: replacement.replace(path)):
        try:
            action()
        except PermissionError:
            continue
        raise AssertionError(f'candidate was writable or replaceable: {path}')
"""
        paths = [self.files["d"], self.files["e"]]
        verify, publish = w._verify, w.write_once
        checked = []

        def exercise(stage):
            child = run_child([sys.executable, "-B", "-c", probe, *paths],
                              timeout=10, capture_output=True)
            self.assertEqual(child.returncode, 0, child.stderr)
            checked.append(stage)

        def before_pin(path, expected):
            if not checked:
                exercise("pin")
            verify(path, expected)

        def before_publish(path, value):
            if path.name == "scores.json":
                exercise("publish")
            return publish(path, value)

        with patch.object(w, "_verify", before_pin), patch.object(w, "write_once", before_publish):
            self.measure()
        self.assertEqual(checked, ["pin", "publish"])
        for path in paths:
            path.write_bytes(b"released")
            path.with_suffix(".other").replace(path)

    def test_existing_writer_aborts_and_releases_first_candidate(self):
        with self.files["e"].open("r+b"), self.assertRaises(PermissionError):
            self.measure()
        self.assertFalse(self.calls)
        self.assertFalse((self.out/"scores.json").exists())
        self.files["d"].write_bytes(b"released")

    def test_final_candidate_hash_rechecked(self):
        for name in ("d", "e"):
            self.out = self.root / f"last-{name}"
            def changed(path):
                if self.calls and path == self.files[name]:
                    return "0"*64
                return file_digest(path)
            self.calls.clear()
            with patch.object(w, "file_digest", changed), self.assertRaisesRegex(ValueError, "changed file"):
                self.measure()
            self.assertTrue(self.calls)
            self.assertFalse((self.out/"scores.json").exists())
            self.files[name].write_bytes(name.encode())
