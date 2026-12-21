"""Synthetic V04 integration. Never initialize llama, datasets or GPU."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation import task_runner as runner
from evaluation.manifest import digest, file_digest
from evaluation.tasks import OPTION_LABELS, PILOT_OPTION_IDS, PARSER_VERSION, run_tasks


class Tokenizer:
    def id_to_token(self, value):
        return str(value) if value <= 300 else None

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if text in OPTION_LABELS:
            return SimpleNamespace(ids=[PILOT_OPTION_IDS[OPTION_LABELS.index(text)]])
        return SimpleNamespace(ids=list(text.encode()))

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return bytes(i for i in ids if self.id_to_token(i) is not None).decode()


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root/"model"
        self.model.write_bytes(b"synthetic")
        self.exe = self.root/"reader"
        self.exe.write_bytes(b"fixture")
        self.rows = [dict(id="m", domain="mmlu", subject="math", choices=list("1234"),
                          question="Two?", answer=1),
                     dict(id="g", domain="gsm8k", question="Twice one?", answer="#### 2")]
        self.manifest = dict(split="synthetic", rows=self.rows)
        self.config = dict(out=self.root/"run", layers=34, manifest_sha256=digest(self.manifest),
                           model_sha256=file_digest(self.model))
        self.backend = runner.Backend(self.exe, Tokenizer(), 300, "Vulkan0", "pci:fake",
                                      {"reader": self.exe}, {})
        for key, kwargs in [("_backend", dict(return_value=self.backend)),
                            ("subprocess.run", dict(side_effect=self.fake))]:
            mock = patch("evaluation.task_runner." + key, **kwargs)
            started = mock.start()
            if key == "subprocess.run":
                self.process = started
            self.addCleanup(mock.stop)
        self.generation = [*b"#### 2", 300]
        self.reason = 1
        self.fault = ""

    def fake(self, args, *, stdout, **kwargs):
        exe, model, layers, device, identity, inputs, output = args
        self.assertEqual((exe, model, layers, device, identity),
                         (self.exe, self.model, "34", "Vulkan0", "pci:fake"))
        data = Path(inputs).read_bytes()
        self.assertEqual(struct.unpack_from("<4s6i", data), (b"QG01", 2, 300, *PILOT_OPTION_IDS))
        result = bytearray(struct.pack("<4s2i", b"QO01", 2, 768))
        cursor = 28
        for i in range(2):
            kind, length, size = struct.unpack_from("<3i", data, cursor)
            self.assertEqual(kind, i)
            cursor += 12
            ids = struct.unpack_from(f"<{length}i", data, cursor)
            cursor += 4*length
            self.assertEqual(bytes(ids), data[cursor:cursor+size])
            cursor += size
            if self.fault == "prompt":
                ids = tuple(reversed(ids))
            result += struct.pack("<5i", i, kind, 0 if self.fault == "kv" else -1,
                                  self.reason if i else 0, len(self.generation) if i else 0)
            result += struct.pack(f"<{length}i", *ids)
            if i:
                result += struct.pack(f"<{len(self.generation)}i", *self.generation)
            else:
                result += struct.pack("<4f", 0, 3, 3, float("nan") if self.fault == "nan" else -2)
        self.assertEqual(cursor, len(data))
        log = ("load_tensors: offloaded 34/37 layers to GPU\n"
               "qwen3_generate device=Vulkan0 id=pci:fake requested_gpu_layers=34 "
               "n_ctx=768 n_vocab=151936 eos_id=300 option_ids=362,425,356,422\n"
               "qwen3_runtime n_batch=512 n_ubatch=512 n_threads=6 n_threads_batch=6 type_k=f16 type_v=f16\n")
        if self.fault == "options":
            log = log.replace("362,425", "425,362")
        elif self.fault == "offload":
            log = log.replace("34/37", "33/37")
        elif self.fault == "eos":
            log = log.replace("eos_id=300", "eos_id=299")
        elif self.fault == "runtime":
            log = log.replace("n_ubatch=512", "n_ubatch=256")
        elif self.fault == "short":
            result.pop()
        elif self.fault == "context":
            struct.pack_into("<i", result, 8, 512)
        elif self.fault == "index":
            struct.pack_into("<i", result, 12, 1)
        stdout.write(log.encode())
        if self.fault == "process":
            Path(output).write_bytes(b"partial")
            raise subprocess.CalledProcessError(1, args)
        if self.fault == "model":
            self.model.write_bytes(b"changed")
        if self.fault == "reader":
            self.exe.write_bytes(b"changed")
        if self.fault == "inputs":
            Path(inputs).write_bytes(b"changed")
        Path(output).write_bytes(result + (b"x" if self.fault == "tail" else b""))

    def invoke(self):
        return run_tasks(self.model, self.manifest, self.config)

    def test_choice_and_generation(self):
        result = self.invoke()
        self.assertEqual(result, self.config["out"]/"records.jsonl")
        a, b = map(json.loads, result.read_text().splitlines())
        self.assertEqual((a["id"], a["prediction"], a["stop_reason"]), ("m", 1, "choices"))
        self.assertEqual((b["prediction"], b["token_count"], b["stop_reason"]), (2, 7, "eos"))
        self.assertEqual(a["option_logits"], [0., 3., 3., -2.])
        self.assertEqual(b["generated_ids"], self.generation)
        for r in (a, b):
            self.assertEqual(r["status"], "correct")
            self.assertEqual(r["parser_version"], PARSER_VERSION)
            for name in ("prompt_sha256", "tokens_sha256", "template_sha256"):
                self.assertEqual(len(r[name]), 64)
        self.assertTrue((result.parent/"summary.json").exists())
        with self.assertRaises(FileExistsError):
            self.invoke()

    def test_errors_count_against_accuracy(self):
        for gen, reason, status in [([300], 1, "invalid"), ([42]*512, 2, "truncated"),
                                     ([*b"#### 1", 300], 1, "incorrect")]:
            self.config["out"] = self.root/status
            self.generation, self.reason = gen, reason
            result = self.invoke()
            summary = json.loads((result.parent/"summary.json").read_bytes())["tasks"]["gsm8k"]
            self.assertEqual((summary[status], summary["accuracy"]), (1, 0))

    def test_undefined_id_cannot_be_silently_removed(self):
        self.generation = [*b"#### 2", 151935, 300]
        result = self.invoke()
        row = json.loads(result.read_text().splitlines()[1])
        self.assertEqual(row["generated_ids"], self.generation)
        self.assertEqual((row["status"], row["prediction"]), ("invalid", None))

    def test_spanish_diagnostic_uses_raw_text_and_same_stop_contract(self):
        from evaluation.spanish import spanish_manifest
        es = spanish_manifest()["rows"][7]
        self.rows[1] = es
        self.manifest["split"] = "dev"
        self.config["manifest_sha256"] = digest(self.manifest)
        answer = list(es["answer"].encode())
        for i, (ids, reason, status) in enumerate((
                ([32, *answer, 10, 300], 1, "correct"),
                ([*answer, 46, 300], 1, "incorrect"),
                ([*answer, 151935, 300], 1, "invalid"),
                ([300], 1, "invalid"), ([42]*512, 2, "truncated"))):
            self.config["out"] = self.root / str(i)
            self.generation, self.reason = ids, reason
            result = self.invoke()
            row = json.loads(result.read_text(encoding="utf-8").splitlines()[1])
            self.assertEqual(row["domain"], "local_es")
            self.assertEqual(row["status"], status)
            self.assertEqual(row["tokens_sha256"], digest(list(es["question"].encode())))
        self.manifest["split"] = "synthetic"
        self.config.update(out=self.root/"wrong", manifest_sha256=digest(self.manifest))
        with self.assertRaises(ValueError):
            self.invoke()

    def test_infrastructure(self):
        for fault in ("kv", "prompt", "nan", "tail", "options", "reason", "inputs", "reader",
                      "process", "short", "context", "index", "offload", "eos", "runtime", "model"):
            self.fault = fault
            self.reason = 2 if fault == "reason" else 1
            self.config["out"] = out = self.root/("case-" + fault)
            with self.subTest(fault=fault), self.assertRaises((ValueError, subprocess.CalledProcessError)):
                self.invoke()
            rows = list(map(json.loads, (out/"records.jsonl").read_text().splitlines()))
            self.assertEqual([r["id"] for r in rows], ["m", "g"])
            self.assertTrue(all(r["status"] == "infrastructure_error" for r in rows))
            self.assertFalse((out/"summary.json").exists())
            self.assertTrue((out/"output.bin").exists())
            self.exe.write_bytes(b"fixture")

    def test_bad_trace_never_scores(self):
        for i, ids in enumerate(([300, 10], [10], [151936, 300], [10]*512+[300])):
            self.config["out"] = self.root/str(i)
            self.generation = ids
            with self.assertRaises(ValueError):
                self.invoke()
            self.assertFalse((self.config["out"]/"summary.json").exists())

    def test_model_pin_before_backend(self):
        self.config["model_sha256"] = "0"*64
        with patch("evaluation.task_runner._backend") as backend, self.assertRaises(ValueError):
            self.invoke()
        backend.assert_not_called()
        self.assertEqual(len((self.config["out"]/"records.jsonl").read_text().splitlines()), 2)

    def test_reject_before_execution(self):
        for i, manifest in enumerate([dict(self.manifest, split="test"),
                                    dict(self.manifest, rows=[self.rows[0]]*2),
                                    dict(self.manifest, rows=[dict(self.rows[0], answer=True)]),
                                    dict(self.manifest, rows=[dict(self.rows[1], question="x"*41000)]),
                                    dict(self.manifest, rows=[dict(self.rows[1], answer="bad")]),
                                    self.manifest]):
            self.config.update(out=self.root/str(i), manifest_sha256=digest(manifest) if i < 5 else "0"*64)
            with self.assertRaises(ValueError):
                run_tasks(self.model, manifest, self.config)
        self.process.assert_not_called()
