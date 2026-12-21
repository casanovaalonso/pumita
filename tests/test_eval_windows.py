"""V02 synthetic development windows. No devices or weights."""
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluation import windows as w
from evaluation.data import DOMAINS, RULE, TOKENIZER
from evaluation.manifest import digest, file_digest


def synthetic():
    dev = []
    for i in range(256):
        tokens = [int(x) for x in f"{i:0256b}"]
        dev.append(dict(id=f"d{i}", domain=DOMAINS[i % 4], tokenizer_revision=TOKENIZER,
                        sampling=RULE, tokens=tokens, tokens_sha256=digest(tokens)))
    return dict(dev=dev, fit=[{"id": "never"}], hashes={"dev": digest(dev)})


def trace(layers, n, tokens=None, logits=None):
    lines = [f"load_tensors: offloaded {layers}/37 layers to GPU"]
    for i in range(37):
        device = "CPU" if i < 37-layers else "Vulkan0"
        lines.append(f"load_tensors: layer {i} assigned to device {device}, is_swa = 0")
    for j in range(n):
        lines.extend([f"qwen3_window index={j}",
                      f"qwen3_logits device=Vulkan0 id=pci:fake requested_gpu_layers={layers} "
                      "n_ctx=256 n_batch=256 n_ubatch=256 n_threads=6 n_threads_batch=6 "
                      "type_k=f16 type_v=f16 n_vocab=2 first_logit=128 last_logit=254 text_verified=0"])
        for i in range(36):
            for name in "attn_q attn_k attn_v attn_output ffn_gate ffn_up ffn_down".split():
                lines.append(f"qwen3_matmul weight=blk.{i}.{name}.weight backend=Vulkan0")
        lines.append("qwen3_matmul weight=output.weight backend=Vulkan0")
        input_hash = sha256(tokens[j]).hexdigest() if tokens is not None else "a"*64
        output_hash = sha256(logits[j]).hexdigest() if logits is not None else "b"*64
        lines.append(f"qwen3_digest index={j} ids_sha256={input_hash} logits_sha256={output_hash}")
    return "\n".join(lines)


class WindowsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "new"
        self.view = synthetic()
        self.calls = []
        self.inputs = []
        self.files = {k: self.root / k for k in ("bf16", "a0", "reader")}
        for k, p in self.files.items():
            p.write_bytes(k.encode())
        self.reader = w.Reader(self.files, {k: file_digest(v) for k, v in self.files.items()},
                               "Vulkan0", "pci:fake", 2, "f"*64, {})
        for key, kwargs in [("_load_view", dict(return_value=self.view)),
                            ("_reader", dict(return_value=self.reader)),
                            ("subprocess.run", dict(side_effect=self.fake))]:
            mock = patch("evaluation.windows." + key, **kwargs)
            mock.start()
            self.addCleanup(mock.stop)

    def fake(self, args, *, stdout, **kwargs):
        exe, model, layers, device, identity, ids, output, flag, count = args
        n = int(count)
        self.assertEqual(flag, "--batch")
        self.assertEqual(Path(ids).stat().st_size, n*1024)
        self.inputs.append(Path(ids))
        self.calls.append((Path(model).name, int(layers), n))
        logits = np.zeros((n, 127, 2), "<f4")
        logits[:, :, 1] = int(Path(model).name == "a0")
        logits[:, 0, 0] = np.arange(n)
        tokens = np.fromfile(ids, dtype="<i4").reshape(n, 256)
        if getattr(self, "swap", None) == "ids":
            tokens = tokens[::-1]
            logits = logits[::-1]
        (logits[::-1] if getattr(self, "swap", None) == "output" else logits).tofile(output)
        stdout.write(trace(int(layers), n, tokens, logits).encode())
        if hasattr(self, "mutate"):
            self.mutate(Path(output))

    def run_dev(self, diagnostic=True, batch=4):
        return w.run(self.root/"view", self.out, diagnostic=diagnostic, batch=batch)

    def test_diagnostic(self):
        result = self.run_dev()
        self.assertEqual(self.calls, [("bf16", 34, 4), ("bf16", 34, 4), ("a0", 37, 4),
                                      ("a0", 37, 4), ("a0", 34, 4)])
        self.assertEqual(len(result["pairs"]), 5)
        for key in ("bf16_to_bf16_repeat", "a0_to_a0_repeat", "a0_to_common"):
            self.assertEqual(result["pairs"][key]["mean_kl"], 0)
            self.assertEqual(result["pairs"][key]["max_logit_delta"], 0)
        self.assertGreater(result["pairs"]["bf16_to_a0"]["mean_kl"], 0)
        self.assertEqual(result, json.loads((self.out/"scores.json").read_bytes()))
        rows = json.loads((self.out/"0000"/"records.json").read_bytes())["bf16_to_a0"]
        self.assertEqual([r["doc_id"] for r in rows], ["d0", "d1", "d2", "d3"])
        self.assertEqual(tuple(r["domain"] for r in rows), DOMAINS)
        self.assertFalse(list(self.out.rglob("*.bin")))
        with self.assertRaises(FileExistsError):
            self.run_dev()

    def test_full(self):
        result = self.run_dev(False, 15)
        self.assertEqual(len(self.calls), 36)
        self.assertEqual(self.calls[-1], ("a0", 37, 1))
        self.assertEqual(result["pairs"]["bf16_to_a0"]["count"], 32512)
        self.assertFalse(list(self.out.rglob("*.bin")))

    def test_input_rejection(self):
        for batch in (3, 17, True):
            with self.assertRaises(ValueError):
                self.run_dev(batch=batch)
        for i, change in enumerate(("hash", "test", "domain", "tokens", "size")):
            self.out = self.root / str(i)
            self.view.update(synthetic())
            if change == "size":
                self.view["dev"].pop()
            elif change == "test":
                self.view["test"] = []
            elif change == "hash":
                self.view["hashes"]["dev"] = "0"*64
            elif change == "domain":
                self.view["dev"][0]["domain"] = "code"
            else:
                self.view["dev"][-1]["tokens"][0] = True
            if change != "hash":
                self.view["hashes"]["dev"] = digest(self.view["dev"])
            with self.assertRaises(ValueError):
                self.run_dev()
            self.view.pop("test", None)
        self.assertFalse(self.calls)

    def test_tokens_changed(self):
        def corrupt(output):
            self.inputs[-1].write_bytes(bytes(4096))
        self.mutate = corrupt
        with self.assertRaisesRegex(ValueError, "changed file"):
            self.run_dev()
        self.assertFalse(self.inputs[-1].exists())
        self.assertFalse(list(self.out.rglob("*.bin")))
        self.assertFalse((self.out/"scores.json").exists())

    def test_foreign_output(self):
        def inject(output):
            (self.out/"0000"/"a0.bin").write_bytes(b"keep")
            self.scratch = output.parent
            (self.scratch/"a0.bin").write_bytes(b"conflict")
        self.mutate = inject
        with self.assertRaises(FileExistsError):
            self.run_dev(False)
        self.assertEqual((self.out/"0000"/"a0.bin").read_bytes(), b"keep")
        self.assertFalse(self.scratch.exists())

    def test_partial_reader_failure(self):
        def partial(output):
            self.scratch = output.parent
            output.write_bytes(b"partial")
            raise failure
        self.mutate = partial
        for failure in (subprocess.CalledProcessError(8, "fake"), subprocess.TimeoutExpired("fake", 1)):
            self.out = self.root / type(failure).__name__
            with self.assertRaises(type(failure)):
                self.run_dev()
            self.assertFalse(self.scratch.exists())
            self.assertFalse(self.inputs[-1].exists())
            self.assertTrue((self.out/"0000"/"bf16.log").exists())
            self.assertFalse((self.out/"scores.json").exists())

    def test_window_permutation(self):
        for self.swap in ("ids", "output"):
            self.out = self.root / self.swap
            with self.subTest(self.swap), self.assertRaisesRegex(ValueError, "window digest"):
                self.run_dev()
            self.assertFalse((self.out/"scores.json").exists())

    def test_tampering(self):
        for field in ("bf16.json", "bf16.bin", "bf16.log", "runtime.json", "model", "short"):
            self.out = self.root / field.replace(".", "-")
            def corrupt(output):
                folder = self.out / "0000"
                (folder / "unrelated.bin").write_bytes(b"keep")
                if output.name == "a0.bin":
                    target = {"model": self.files["a0"], "runtime.json": self.out/"runtime.json",
                              "short": output, "bf16.bin": output.parent/"bf16.bin"}.get(field, folder / field)
                    target.write_bytes(b"tamper")
            self.mutate = corrupt
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_dev()
            self.assertFalse((self.out/"scores.json").exists())
            self.assertEqual((self.out/"0000"/"unrelated.bin").read_bytes(), b"keep")
            self.files["a0"].write_bytes(b"a0")

    def test_log_markers(self):
        log = trace(34, 2)
        stamp = log.splitlines()[-1]
        for bad in (log.replace("index=1", "index=0"), log.replace("verified=0", "verified=1"),
                    log.replace(stamp, ""), log + "\n" + stamp, log.replace(stamp, stamp.replace("=1 ", "=0 ")),
                    log.replace("37 layers", "36 layers"), log.replace("blk.0.", "blk.1.")):
            with self.assertRaises(ValueError):
                w._configs(bad, self.reader, 34, 2)
