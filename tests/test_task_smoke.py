"""Exercise both V04 orders using the Python runner and a synthetic binary reader."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

from evaluation import task_runner
from evaluation.manifest import file_digest
from test_task_runner import Tokenizer

# tools/reference.py can shadow the test directory in combined discovery.
sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import task_smoke as smoke
sys.path.remove(str(Path(__file__).resolve().parent / "reference"))


class TaskSmokeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root/"smoke"
        models = {}
        for arm, layers in (("bf16", 34), ("a0", 37)):
            path = self.root/arm
            path.write_bytes(arm.encode())
            models[arm] = path, file_digest(path), layers
        exe = self.root/"exe"
        exe.write_bytes(b"fixture")
        token_path = self.root/"tokenizer"
        token_path.write_bytes(b"synthetic-tokenizer")
        details = dict(adapter=dict(vulkan=dict(driver="1", budget_bytes=800)), environment={})
        backend = task_runner.Backend(exe, Tokenizer(), 300, "Vulkan0", "pci:fake",
                                      {"exe": exe, "tokenizer": token_path}, details)
        self.calls = []
        self.fault = ""
        for target, kwargs in [(smoke.__name__ + "._models", dict(return_value=models)),
                               (smoke.__name__ + "._tokenizer", dict(return_value=Tokenizer(), create=True)),
                               (smoke.__name__ + ".TOKENIZER", dict(new=file_digest(token_path), create=True)),
                               ("evaluation.task_runner._backend", dict(return_value=backend)),
                               ("evaluation.task_runner.subprocess.run", dict(side_effect=self.reader))]:
            mock = patch(target, **kwargs)
            mock.start()
            self.addCleanup(mock.stop)

    def reader(self, args, *, stdout, **kwargs):
        exe, model, layers, device, identity, inputs, output = args
        data = inputs.read_bytes()
        magic, count, eos, *opts = struct.unpack_from("<4s6i", data)
        self.assertEqual((magic, eos), (b"QG01", 300))
        cursor = 28
        seq = []
        result = bytearray(struct.pack("<4s2i", b"QO01", count, 768))
        for i in range(count):
            kind, length, size = struct.unpack_from("<3i", data, cursor)
            cursor += 12
            raw = data[cursor:cursor+length*4]
            cursor += length*4
            seq.append(data[cursor:cursor+size])
            cursor += size
            if kind:
                text = b"#### 999" if model.name == "a0" else b"#### -1"
                if self.calls and self.fault == "swap":
                    text = b"#### 998"
                ids = [*text, eos]
                result += struct.pack("<5i", i, kind, -1, 1, len(ids)) + raw
                result += struct.pack(f"<{len(ids)}i", *ids)
            else:
                result += struct.pack("<5i", i, kind, -1, 0, 0) + raw
                result += struct.pack("<4f", 0, 1, 2, 4 if self.fault == "logits" and self.calls else 3)
        self.calls.append((model.name, seq))
        output.write_bytes(result)
        stdout.write((f"load_tensors: offloaded {layers}/37 layers to GPU\n"
                      f"qwen3_generate device={device} id={identity} requested_gpu_layers={layers} "
                      "n_ctx=768 n_vocab=151936 eos_id=300 option_ids=362,425,356,422\n"
                      "qwen3_runtime n_batch=512 n_ubatch=512 n_threads=6 n_threads_batch=6 type_k=f16 type_v=f16\n").encode())

    def test_examples_manual(self):
        manifest, oracle = smoke.examples()
        rows = manifest["rows"]
        self.assertEqual(len({r["id"] for r in rows}), 20)
        expected = [17, 8, 42, 9, -3, 0, 1250, 15, 23, 12]
        for j, value in enumerate(expected):
            m, g = rows[2*j:2*j+2]
            self.assertEqual((m["domain"], g["domain"]), ("mmlu", "gsm8k"))
            self.assertEqual(int(m["choices"][m["answer"]]), value)
            self.assertEqual(int(g["answer"].split()[-1].replace(",", "")), value)
            self.assertEqual(oracle[m["id"]]["pair"], oracle[g["id"]]["pair"])
            self.assertEqual(oracle[m["id"]]["expected"], value)
            self.assertTrue(oracle[g["id"]]["category"])

    def test_two_models_and_orders(self):
        report = smoke.run(self.out, ["a0", "bf16"])
        self.assertTrue(report["passed"])
        self.assertEqual([x[0] for x in self.calls], ["a0", "a0", "bf16", "bf16"])
        self.assertEqual(self.calls[0][1], self.calls[1][1][::-1])
        self.assertEqual(self.calls[0][1], self.calls[2][1])
        self.assertEqual(report["runs"]["a0-forward"]["tasks"]["gsm8k"]["incorrect"], 10)
        self.assertEqual(len(report["model_differences"]), 10)
        self.assertEqual(report, json.loads((self.out/"comparison.json").read_bytes()))
        with self.assertRaises(FileExistsError):
            smoke.run(self.out, ["a0"])

    def test_order_effect_kept(self):
        for fault in ("swap", "logits"):
            self.calls.clear()
            self.fault = fault
            folder = self.root/fault
            report = smoke.run(folder, ["a0"])
            self.assertFalse(report["passed"])
            self.assertEqual(len(report["discrepancies"]), 10)
            self.assertTrue((folder/"comparison.json").exists())
            for order in ("forward", "reverse"):
                self.assertTrue((folder/f"a0-{order}"/"records.jsonl").exists())

    def test_spanish_separate(self):
        report = smoke.run(self.out, ["a0"], local_es=True)
        self.assertTrue(report["passed"])
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0][1], self.calls[1][1][::-1])
        self.assertEqual(report["runs"]["a0-forward"]["tasks"]["local_es"]["count"], 50)
        self.assertEqual(set(report["runs"]["a0-forward"]["tasks"]), {"local_es"})

    def test_bad_status_stable_across_orders(self):
        original = task_runner._parse

        def incorrect_parser(*args):
            rows = original(*args)
            for result in rows:
                if result["stop_reason"] == "eos":
                    result["status"] = "correct"
            return rows

        with patch("evaluation.task_runner._parse", side_effect=incorrect_parser):
            report = smoke.run(self.out, ["a0"])
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["discrepancies"]), 20)
        self.assertTrue(all("status" in d["fields"] for d in report["discrepancies"]))

    def test_token_and_parser_drift(self):
        original = smoke._read

        def drift(path, *args):
            records, runtime, summary = original(path, *args)
            if path.parent.name == "bf16-reverse":
                records[0]["tokens_sha256"] = "a"*64
                records[1]["parser_version"] = "changed"
                summary["tasks"]["mmlu"]["count"] -= 1
            return records, runtime, summary

        with patch.object(smoke, "_read", side_effect=drift):
            report = smoke.run(self.out, ["a0", "bf16"])
        self.assertFalse(report["passed"])
        fields = {k for d in report["discrepancies"] for k in d["fields"]}
        self.assertEqual(fields, {"tokens_sha256", "parser_version", "counts"})

    def test_consistent_wrong_prediction(self):
        original = task_runner._parse

        def incorrect_parser(*args):
            rows = original(*args)
            for result in rows:
                if result["stop_reason"] == "eos":
                    result.update(prediction=998, status="incorrect")
            return rows

        with patch("evaluation.task_runner._parse", side_effect=incorrect_parser):
            report = smoke.run(self.out, ["a0"])
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["discrepancies"]), 20)
        self.assertTrue(all("prediction" in d["fields"] for d in report["discrepancies"]))

    def test_internally_consistent_fabricated_rows(self):
        original = task_runner._parse
        for domain in ("mmlu", "gsm8k"):
            def fabricate(stream, questions, *args):
                records = original(stream, questions, *args)
                for q, r in zip(questions, records, strict=True):
                    if q["domain"] != domain:
                        continue
                    if domain == "mmlu":
                        logits = [float(i == q["answer"]) for i in range(4)]
                        r.update(option_logits=logits, prediction=q["answer"], status="correct")
                    else:
                        ids = [*q["answer"].encode(), 300]
                        r.update(generated_ids=ids, token_count=len(ids), status="correct",
                                 prediction=int(q["answer"][5:].replace(",", "")))
                return records

            with self.subTest(domain=domain), patch("evaluation.task_runner._parse", side_effect=fabricate):
                report = smoke.run(self.root/domain, ["a0"])
                self.assertFalse(report["passed"])
                self.assertEqual([d["fields"] for d in report["discrepancies"]], [["output.bin"]]*2)

    def test_runtime_contract(self):
        original = smoke._read
        for field in ("driver", "environment", "budget_bytes", "options", "tokenizer", "argmax"):
            def drift(path, *args):
                records, runtime, summary = original(path, *args)
                if field == "tokenizer":
                    runtime["files"]["tokenizer"] = "0"*64
                elif field == "options":
                    runtime["option_ids"].reverse()
                elif field == "argmax":
                    for r in records:
                        if r["domain"] == "mmlu":
                            r["option_logits"].reverse()
                elif path.parent.name.endswith("reverse"):
                    if field == "environment":
                        runtime["details"]["environment"]["GGML_VK_VISIBLE_DEVICES"] = "2"
                    else:
                        runtime["details"]["adapter"]["vulkan"][field] = 900
                return records, runtime, summary

            with self.subTest(field=field), patch.object(smoke, "_read", side_effect=drift):
                report = smoke.run(self.root/("case-" + field), ["a0"])
                self.assertEqual(report["passed"], field == "budget_bytes")

    def package(self):
        folder = self.root/"package"
        folder.mkdir(exist_ok=True)
        model = folder/"model.gguf"
        model.write_bytes(b"synthetic base")
        report = dict(profile="qwen3-8b-base", encoder="h64-beam4-q4",
                      input_sha256="2b7fc0362396a31971f733ed7798e677116deccb60b3329c21a0f623878e73ef",
                      model_sha256=file_digest(model), bytes=model.stat().st_size, gpu_uuid="1"*32,
                      table_sha256="ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f",
                      ggml_base_sha256="a"*64, h64_sha256="b"*64, beam_sha256="c"*64,
                      tensors=dict(trellis2=102, q4_0=6, q8_0=146, f32=145))
        (folder/"report.json").write_text(json.dumps(report), encoding="utf-8")
        return folder, report

    def test_base_audit(self):
        package, source = self.package()
        pin = file_digest(package/"report.json")
        with patch.object(smoke, "run_tasks", wraps=smoke.run_tasks) as runner:
            report = smoke.run(self.out, ["base"], package=package, report_sha256=pin)
            self.assertEqual([x.args[2]["gpu"] for x in runner.call_args_list],
                             ["uuid:" + source["gpu_uuid"]] * 2)
        self.assertTrue(report["passed"])
        self.assertEqual(set(report["runs"]), {"base-forward", "base-reverse"})
        self.assertEqual([x[0] for x in self.calls], ["model.gguf", "model.gguf"])
        self.assertEqual(report["package_sha256"], file_digest(self.out/"package.json"))
        audit = json.loads((self.out/"package.json").read_bytes())
        self.assertEqual(audit["report_sha256"], pin)
        self.assertEqual(audit["report"], source)
        self.assertEqual(json.loads((self.out/"forward.json").read_bytes()), smoke.examples()[0])
        for name in report["runs"]:
            runtime = json.loads((self.out/name/"runtime.json").read_bytes())
            self.assertEqual((runtime["layers"], runtime["model_sha256"]), (37, source["model_sha256"]))

    def test_base_contract_only(self):
        package, _ = self.package()
        options = dict(package=package, report_sha256=file_digest(package/"report.json"))
        for models, kwargs in [(["base"], {}), (["base"], dict(package=package)),
                               (["base"], dict(report_sha256=options["report_sha256"])),
                               (["a0"], options), (["bf16"], options), (["a0", "base"], options),
                               (["base"], dict(options, local_es=True)),
                               (["base"], dict(options, report_sha256="0"*64))]:
            with self.subTest(models=models, fields=list(kwargs)), self.assertRaises(ValueError):
                smoke.run(self.out, models, **kwargs)
        self.assertFalse(self.calls)
        self.assertFalse(self.out.exists())

    def test_base_does_not_publish_changed_audit(self):
        package, _ = self.package()
        original = smoke.run_tasks

        def mutate(*args):
            records = original(*args)
            (self.out/"package.json").write_bytes(b"{}")
            return records

        with patch.object(smoke, "run_tasks", side_effect=mutate), self.assertRaises(ValueError):
            smoke.run(self.out, ["base"], package=package, report_sha256=file_digest(package/"report.json"))
        self.assertFalse((self.out/"comparison.json").exists())

    def test_base_mutations(self):
        package, source = self.package()
        path = package/"report.json"
        for field in source:
            changed = {"bytes": 1, "profile": "other", "encoder": "other", "gpu_uuid": "1"*31,
                       "tensors": dict(source["tensors"], f32=146)}.get(field, "0"*64)
            path.write_text(json.dumps(dict(source, **{field: changed})), encoding="utf-8")
            with self.subTest(field=field), self.assertRaises(ValueError):
                smoke.run(self.out, ["base"], package=package, report_sha256=file_digest(path))
        path.write_text('{"profile":"other",' + json.dumps(source)[1:], encoding="utf-8")
        with self.assertRaises(ValueError):
            smoke.run(self.out, ["base"], package=package, report_sha256=file_digest(path))
        path.write_text(json.dumps(source), encoding="utf-8")
        (package/"model.gguf").write_bytes(b"x"*source["bytes"])
        with self.assertRaises(ValueError):
            smoke.run(self.out, ["base"], package=package, report_sha256=file_digest(path))
        self.assertFalse(self.calls)
        self.assertFalse(self.out.exists())
