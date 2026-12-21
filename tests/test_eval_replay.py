import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.replay import read_logits, execution, vocabulary


class ReplayTests(unittest.TestCase):
    def test_source_pins(self):
        import json
        from evaluation.replay import ROOT, ROWS, DOC, check_source, TOKENIZER, PILOT_TEXT
        from evaluation.manifest import digest
        lock = json.loads((ROOT / "experiments/fisher/pilot-window.json").read_bytes())
        gguf = json.loads((ROOT / "docs/validacion-amd/protocolo-v0.json").read_bytes())["local_reference"]
        runtime = dict(tokenizer=TOKENIZER, text=PILOT_TEXT)
        metadata = dict(doc_id=DOC, ids_sha256=lock["ids_sha256"], vocab_sha256=lock["vocab_sha256"],
                        model_sha256=gguf["bf16_sha256"], rows=ROWS, vocab_size=151936,
                        runtime_sha256=digest(runtime))
        source = dict(gguf_sha256=gguf["bf16_sha256"], tokens_sha256=lock["ids_sha256"],
                      source_sha256=lock["source_sha256"], rows=127, vocab=151936,
                      precision="BF16 weights, FP32 compute and logits",
                      weight_sample=dict(tensors=399, elements=400, different=0, max_abs=0.))
        check_source(source, metadata, runtime)
        for field in source:
            with self.assertRaises(ValueError):
                check_source({**source, field: None}, metadata, runtime)
        for field in metadata:
            with self.assertRaises(ValueError):
                check_source(source, {**metadata, field: None}, runtime)
        with self.assertRaises(ValueError):
            check_source(source, metadata, {**runtime, "tokenizer": "another"})
        for bad in (dict(tensors=398), dict(elements=0), dict(different=401), dict(max_abs=np.nan)):
            with self.assertRaises(ValueError):
                check_source(dict(source, weight_sample={**source["weight_sample"], **bad}), metadata, runtime)

    def test_strict_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores"
            for size in (127 * 8 + 1, 126 * 8):
                path.write_bytes(bytes(size))
                with self.assertRaises(ValueError):
                    read_logits(path, 2)
            path.write_bytes(bytes(127 * 8))
            logits = read_logits(path, 2)
            self.assertEqual(logits.shape, (127, 2))
            self.assertFalse(logits.flags.writeable)
            del logits

    def test_actual_offload_and_contract(self):
        line = ("load_tensors: offloaded 34/37 layers to GPU\n"
                "qwen3_logits device=Vulkan1 id=luid:1234 requested_gpu_layers=34 "
                "n_ctx=256 n_batch=256 n_ubatch=256 n_threads=6 n_threads_batch=6 "
                "type_k=f16 type_v=f16 n_vocab=151936 first_logit=128 last_logit=254 text_verified=1")
        for i in range(37):
            backend = "CPU" if i < 3 else "Vulkan1"
            line += f"\nload_tensors: layer {i:3} assigned to device {backend}, is_swa = 0"
            if i == 36:
                break
            for name in "attn_q attn_k attn_v attn_output ffn_gate ffn_up ffn_down".split():
                line += f"\nqwen3_matmul weight=blk.{i}.{name}.weight backend={backend}"
        line += "\nqwen3_matmul weight=output.weight backend=Vulkan1"
        def verify(log):
            return execution(log, 34, "Vulkan1", "luid:1234", 151936)
        self.assertEqual(verify(line)["reported_offload"], 34)
        ids_only = line.replace("text_verified=1", "text_verified=0")
        with self.assertRaises(ValueError):
            verify(ids_only)
        self.assertEqual(execution(ids_only, 34, "Vulkan1", "luid:1234", 151936,
                                   text_verified=0)["text_verified"], 0)
        with self.assertRaises(ValueError):
            execution(line, 34, "Vulkan1", "luid:1234", 151936, text_verified=0)
        # With op_offload the scheduler can run host-resident weights on Vulkan.
        promoted = verify(line.replace("backend=CPU", "backend=Vulkan1"))
        self.assertEqual(promoted["gpu_products"], 253)
        self.assertEqual(promoted["layer_assignment"][:4], ["CPU"]*3 + ["Vulkan1"])
        for key in ("34/37", "Vulkan1", "luid:1234", "n_ctx=256", "type_v=f16",
                    "first_logit=128", "text_verified=1", "n_vocab=151936"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(line.replace(key, "missing"))
        with self.assertRaises(ValueError):
            verify(line + "\n" + line)
        for log in (line.replace("offloaded", "not offloaded"), line + " suffix",
                    line.replace("to GPU", "to GPU?"), line.replace("backend=Vulkan1", "backend=CPU", 1),
                    line.replace("attn_q.weight", "attn_k.weight", 1), line.rsplit("\n", 1)[0],
                    line.replace("backend=CPU", "backend=Vulkan0", 1),
                    line.replace("device CPU,", "device Vulkan1,", 1)):
            with self.assertRaises(ValueError):
                verify(log)

    def test_require_matched_device_id(self):
        from evaluation.replay import reader_identity
        ids = {"luid": "x", "pci": "00:0A"}
        self.assertEqual(reader_identity(ids, {"pci": "00:0a"}), "pci:00:0a")
        with self.assertRaises(ValueError):
            reader_identity(ids, {"luid": "y"})

    def test_token_order_and_merges_bound(self):
        class Field:
            def __init__(self, value):
                self.value = value

            def contents(self):
                return self.value
        fields = {"tokenizer.ggml.tokens": Field(["ab", "c"]),
                  "tokenizer.ggml.merges": Field(["a b"])}
        size, fingerprint = vocabulary(fields)
        self.assertEqual(size, 2)
        for field, values in (("tokens", ["a", "bc"]), ("tokens", ["c", "ab"]),
                              ("merges", ["b c"])):
            self.assertNotEqual(vocabulary({**fields, "tokenizer.ggml."+field: Field(values)})[1],
                                fingerprint)
