"""Synthetic documents only. Never open a confirmation split here."""
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.data import build_splits, developer_view, verify_splits
from evaluation.manifest import cache_valid, digest, file_digest, write_once


def document(i, domain="prose_en"):
    return dict(id=str(i), origin=f"doc-{i}", text=f"Example {i}",
                tokens=[i, 9000] * 130,
                domain=domain, family="fixture", source="synthetic", version="v0",
                language="es" if domain == "prose_es" else "en",
                license="fixture", use_rights="testing", redistribution="private")


def fixture():
    history = [dict(id=k, category=k, tokens=[8000]) for k in
               ("parent", "windows", "readme", "pilot", "capability")]
    history.append(dict(id="cal", category="calibration", tokens=[8888]*98304))
    history.extend(dict(id=f"old-{i}", category="mmlu256", question=f"Old {i}?")
                   for i in range(256))
    domains = ("prose_en", "math_en", "code", "prose_es")
    return dict(documents=[document(i, domains[i % 4]) for i in range(1792)],
                synthetic=True, tokenizer_revision="fixture", history=history,
                history_evidence={r["category"]: digest(r["category"]) for r in history})


def mmlu(question):
    prompt = ("The following are multiple choice questions (with answers) about high school.\n\n"
              f"{question}\nA. B\nB. A\nC. D\nD. C\nAnswer:")
    return dict(document(2200, "mmlu"), question=question, text=prompt,
                subject="high_school", choices=["B", "A", "D", "C"])


class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = build_splits(fixture(), 11)

    def test_scale_and_replay(self):
        m = self.bundle
        self.assertIsNone(verify_splits(m, expected_sha256=digest(m)))
        for key, n in (("fit", 512), ("dev", 256), ("test", 1024)):
            self.assertEqual(len(m[key]), n)
            self.assertTrue(all(len(r["tokens"]) == 256 for r in m[key]))
        for n in (16, 64, 256, 512):
            self.assertEqual(set(Counter(r["domain"] for r in m["fit"][:n]).values()), {n//4})
        with self.assertRaisesRegex(ValueError, "synthetic"):
            developer_view(m)

    def test_split_before_windows(self):
        m = self.bundle
        fit, test = m["fit"][0], m["test"][0]
        for field in ("origin", "id", "tokens", "normalized_sha256"):
            manifests = dict(m, test=[dict(test, **{field: fit[field]}), *m["test"][1:]])
            with self.assertRaises(ValueError):
                verify_splits(manifests)
        with self.assertRaises(ValueError):
            verify_splits(m, expected_sha256="0"*64)

    def test_release_binds_seed_and_split(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from evaluation.data import save_private
        s = fixture()
        del s["synthetic"]
        rows = {r["text"]: r["tokens"] for r in s["documents"]}
        fake = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=rows[text]))
        with TemporaryDirectory() as root, patch("evaluation.data._real_tokenizer", return_value=fake):
            m = build_splits(s, 20261221)
            changed = build_splits(s, 11)
            self.assertTrue({r["id"] for r in m["test"]} &
                            {r["id"] for r in changed["fit"] + changed["dev"]})
            out = Path(root) / "private"
            for catalog in ({"status": "blocked_pending_custodian_source_lock"},
                            {"status": "approved_for_evaluation",
                             "approved_sources_sha256": digest(m["sources"])}):
                with patch("json.loads", return_value=catalog):
                    with self.assertRaisesRegex(ValueError, "approval"):
                        save_private(out, m)
                    with self.assertRaisesRegex(ValueError, "approval"):
                        developer_view(m)
                    self.assertFalse(out.exists())
            catalog = dict(status="approved_for_evaluation", approved_manifest_sha256=digest(m))
            with patch("json.loads", return_value=catalog):
                with self.assertRaisesRegex(ValueError, "approval"):
                    developer_view(changed)
                with self.assertRaisesRegex(ValueError, "approval"):
                    save_private(out, changed)
                self.assertEqual(set(developer_view(m)), {"fit", "dev", "hashes"})
                with self.assertRaisesRegex(ValueError, "private export"):
                    save_private(out, m)
                self.assertFalse(out.exists())

    def test_reject_before_sampling(self):
        for bad in (dict(id="1"), dict(text=" Example   1 "), dict(tokens=document(1)["tokens"]),
                    dict(use_rights="pending_review"),
                    dict(origin="doc-1"), dict(tokenizer_revision="other"), dict(license=""),
                    dict(tokens=[8888]*256)):
            s = fixture()
            s["documents"][0].update(bad)
            with self.assertRaises(ValueError, msg=str(bad)[:40]):
                build_splits(s, 11)

    def test_question_permuted(self):
        s = fixture()
        s["tasks"] = [mmlu("old   1?")]
        with self.assertRaisesRegex(ValueError, "question"):
            build_splits(s, 11)

    def test_history_incomplete(self):
        for key in ("history", "history_evidence"):
            s = fixture()
            if key == "history":
                s[key].pop()
            else:
                s[key].pop("pilot")
            with self.assertRaises(ValueError):
                build_splits(s, 11)

    def test_overlap_outside_window_and_jaccard(self):
        for length, reason in ((32, "32"), (12, "Jaccard")):
            s = fixture()
            s["documents"][0]["tokens"] = list(range(260))
            other = list(range(500, 760))
            other[:length] = range(length)
            if length == 12:
                # 8 of 10 distinct five-grams, exactly 0.8.
                s["documents"][0]["tokens"] = list(range(10)) * 26
                other = list(range(10)) + [0, 1]
            s["history"].append(dict(id="past", category="pilot", tokens=other))
            with self.assertRaisesRegex(ValueError, reason):
                build_splits(s, 11)

    def test_custody(self):
        from evaluation.data import save_private
        with TemporaryDirectory() as root:
            run = Path(root) / "run"
            with self.assertRaisesRegex(ValueError, "synthetic"):
                save_private(run, self.bundle)
            self.assertFalse(run.exists())

    def test_untrusted_sources(self):
        s = fixture()
        s.pop("synthetic")
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            build_splits(s, 11)
        s = fixture()
        s["documents"][0]["language"] = "es"
        with self.assertRaisesRegex(ValueError, "language"):
            build_splits(s, 11)

    def test_cache(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "data.json"
            write_once(path, {"a": 1})
            with self.assertRaises(FileExistsError):
                write_once(path, {})
            lock = dict(inputs_sha256=digest({"v": 1}), content_sha256=file_digest(path))
            self.assertTrue(cache_valid(path, {"v": 1}, lock))
            self.assertFalse(cache_valid(path, {"v": 2}, lock))
            path.write_bytes(b"tamper")
            self.assertFalse(cache_valid(path, {"v": 1}, lock))

    def test_jaccard_of_selected_window(self):
        s = fixture()
        row = s["documents"][0]
        start = int(digest([11, "window", row["origin"]]), 16) % 257
        row["tokens"] = list(range(512))
        row["tokens"][start:start+256] = list(range(10))*25 + list(range(6))
        s["history"].append(dict(id="past", category="pilot", tokens=list(range(10))+[0, 1]))
        with self.assertRaisesRegex(ValueError, "Jaccard"):
            build_splits(s, 11)

    def test_history_pin(self):
        from evaluation.data import TOKENIZER
        s = fixture()
        s.pop("synthetic")
        s.update(tokenizer_revision=TOKENIZER)
        with self.assertRaisesRegex(ValueError, "history pin"):
            build_splits(s, 11)

    def test_task_prompt(self):
        s = fixture()
        gsm = dict(document(2201, "gsm8k"), question="Three?",
                   text="Three?\nEnd your answer with a single line of the form #### integer.")
        s["tasks"] = [mmlu("New?"), gsm]
        self.assertEqual(len(build_splits(s, 11)["tasks"]), 2)
        for task in (dict(mmlu("Old 1?"), question="New?"),
                     dict(mmlu("New?"), choices=["A", "B", "C", "D"]),
                     dict(gsm, question="Different?")):
            s["tasks"] = [task]
            with self.assertRaisesRegex(ValueError, "prompt"):
                build_splits(s, 11)

    def test_record_run(self):
        from evaluation.manifest import record_run
        assets = {"example": digest("example")}
        args = dict(inputs=assets, parents=assets, models=assets, recipes=assets,
                    compilers={"cc": "1"}, gpu="test device", driver="1.0",
                    commands=["run --test"], seeds=[0])
        with TemporaryDirectory() as root:
            run = Path(root) / "new"
            for key, value in [*dict.fromkeys(args, True).items(), ("seeds", [True]),
                               ("commands", [" "]), ("inputs", {"doc": "bad"}),
                               ("compilers", {"c": ""})]:
                with self.assertRaises(ValueError, msg=key):
                    record_run(run, **dict(args, **{key: value}))
                self.assertFalse(run.exists())
            self.assertEqual(record_run(run, **args), file_digest(run / "runtime.json"))
