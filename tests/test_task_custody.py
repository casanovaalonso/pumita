"""Synthetic custody exercise. Never open task archives, caches or model files."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.data import DOMAINS, build_splits
from evaluation.manifest import digest
from evaluation.task_custody import prepare_tasks, verify_references


class Encoder:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if text in list("ABCD"):
            ids = [ord(text)]
        elif text == "history conflict":
            ids = [8000]*32
        elif text == "corpus conflict":
            ids = [0, 9000]*16
        elif text == "option conflict":
            ids = [1, 9000]*16
        else:
            ids = [10000 + v for v in bytes.fromhex(digest(text))]
        return SimpleNamespace(ids=ids)


def fixtures():
    history = [dict(id=k, category=k, tokens=[8000]*64) for k in
               ("parent", "windows", "readme", "pilot", "capability")]
    history.append(dict(id="cal", category="calibration", tokens=[8888]*98304))
    history.extend(dict(id=f"old-{i}", origin=f"old/{i}", category="mmlu256",
                        question=f"Old {i}?") for i in range(256))
    documents = [dict(id=str(i), origin=f"doc-{i}", text=f"Example {i}",
                      tokens=[i, 9000]*130, domain=DOMAINS[i % 4], family="fixture",
                      source="fake", version="v0", language="es" if i % 4 == 3 else "en",
                      license="fixture", use_rights="testing", redistribution="private")
                 for i in range(1792)]
    bundle = build_splits(dict(documents=documents, history=history, synthetic=True,
                               tokenizer_revision="fixture",
                               history_evidence={r["category"]: digest(r["category"]) for r in history}), 11)
    rows = dict(mmlu=[dict(id=f"m{i}", origin=f"m/{i}", question=f"M {i}?",
                           choices=list("ABCD"), subject=f"s{i % 57}") for i in range(2048)],
                gsm8k=[dict(id=f"g{i}", origin=f"g/{i}", question=f"G {i}?") for i in range(1024)])
    rows["mmlu"].extend([dict(rows["mmlu"][0], id="alias", origin="alias", question="OLD  2?",
                              choices=list("DCBA")),
                         dict(rows["mmlu"][0], id="opt", origin="opt", question="Different?",
                              choices=["option conflict", "B", "C", "D"])])
    rows["gsm8k"].extend(dict(id=k, origin=k, question=k) for k in
                         ("history conflict", "corpus conflict", "EXAMPLE  1"))
    refs = {k: [dict(id=r["id"], projection_sha256=digest(r),
                     answer=2 if k == "mmlu" else "explanation\n#### 3") for r in pool]
            for k, pool in rows.items()}
    plan = dict(synthetic=True, seed=11, corpus_sha256=digest(bundle),
                history_sha256=digest(bundle["sources"]["history_evidence"]),
                tokenizer_revision="fixture", sources={})
    for k in rows:
        plan["sources"][k] = dict(source=k, version="v1", split="test", family=k,
                                  license="fixture", use_rights="testing", redistribution="private",
                                  archive_sha256=digest(k), questions_sha256=digest(rows[k]),
                                  references_sha256=digest(refs[k]), n=len(rows[k])- (2 if k=="mmlu" else 3))
    return bundle, rows, refs, plan


class CustodyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle, cls.rows, cls.refs, cls.plan = fixtures()

    def prepare(self, plan=None, rows=None, corpus=None):
        plan = plan or self.plan
        return prepare_tasks(rows or self.rows, corpus or self.bundle, plan,
                             plan_sha256=digest(plan), synthetic_tokenizer=Encoder())

    def test_separation_and_preselection(self):
        prompts = self.prepare()
        self.assertNotIn("split", prompts)
        self.assertEqual(prompts["excluded"], dict(mmlu=2, gsm8k=3))
        self.assertEqual(len(prompts["questions"]), 3072)
        self.assertEqual(prompts["plan_sha256"], digest(self.plan))
        self.assertFalse(any("answer" in r for r in prompts["questions"]))
        frozen = digest(prompts)
        private = verify_references(self.refs, prompts, self.plan, plan_sha256=digest(self.plan),
                                    prompts_sha256=frozen)
        self.assertEqual(len(private["references"]), 3072)
        self.assertFalse(any("question" in r or "text" in r for r in private["references"]))
        self.assertNotIn("split", private)
        self.assertEqual(digest(prompts), frozen)
        with self.assertRaises(ValueError):
            verify_references(self.refs, dict(prompts, questions=[]), self.plan,
                              plan_sha256=digest(self.plan), prompts_sha256=frozen)
        with self.assertRaises(ValueError):
            verify_references(dict(self.refs, mmlu=[]), prompts, self.plan,
                              plan_sha256=digest(self.plan), prompts_sha256=frozen)

    def test_preflight_before_sampling(self):
        with patch("evaluation.task_custody.sample_mmlu") as draw:
            for field in ("history_sha256", "corpus_sha256", "tokenizer_revision"):
                with self.assertRaises(ValueError):
                    self.prepare(dict(self.plan, **{field: "0"*64}))
            with self.assertRaises(ValueError):
                self.prepare(corpus={"hashes": {}})
            for field in ("license", "version", "archive_sha256", "use_rights"):
                plan = deepcopy(self.plan)
                plan["sources"]["gsm8k"][field] = ""
                with self.assertRaises(ValueError):
                    self.prepare(plan)
            rows = deepcopy(self.rows)
            rows["gsm8k"][-1]["answer"] = "leak"
            plan = deepcopy(self.plan)
            plan["sources"]["gsm8k"]["questions_sha256"] = digest(rows["gsm8k"])
            with self.assertRaises(ValueError):
                self.prepare(plan, rows)
            with self.assertRaises(ValueError):
                prepare_tasks(self.rows, self.bundle, self.plan, plan_sha256="0"*64,
                              synthetic_tokenizer=Encoder())
            with self.assertRaises(ValueError):
                prepare_tasks(self.rows, self.bundle, self.plan, plan_sha256=digest(self.plan))
            draw.assert_not_called()

    def test_strict_reference_boundary(self):
        from evaluation.task_runner import _validate
        prompts = self.prepare()

        def verify(rows, artifact, plan):
            return verify_references(rows, artifact, plan, plan_sha256=digest(plan),
                                     prompts_sha256=digest(artifact))

        for artifact in (prompts, verify(self.refs, prompts, self.plan)):
            with self.assertRaises(ValueError):
                _validate(artifact, {"manifest_sha256": digest(artifact)})
        # Even pinned malformed projections must not be joined to the answer file.
        for change in (dict(questions=[]), dict(answer="leak"), dict(questions=prompts["questions"][:-1])):
            with self.assertRaises(ValueError):
                verify(self.refs, dict(prompts, **change), self.plan)
        for domain, change in (("mmlu", dict(answer=True)), ("gsm8k", dict(answer="3")),
                               ("mmlu", dict(projection_sha256=digest("different"))),
                               ("gsm8k", dict(id="G0"))):
            refs = deepcopy(self.refs)
            refs[domain][0].update(change)
            plan = deepcopy(self.plan)
            plan["sources"][domain]["references_sha256"] = digest(refs[domain])
            with self.assertRaises(ValueError):
                verify(refs, dict(prompts, plan_sha256=digest(plan)), plan)
        refs = dict(self.refs, gsm8k=self.refs["gsm8k"][:-1])
        plan = deepcopy(self.plan)
        plan["sources"]["gsm8k"]["references_sha256"] = digest(refs["gsm8k"])
        with self.assertRaises(ValueError):
            verify(refs, dict(prompts, plan_sha256=digest(plan)), plan)

    def test_denies_incomplete_exclusion_evidence(self):
        for loss in ("history", "test"):
            corpus = deepcopy(self.bundle)
            if loss == "history":
                corpus["sources"]["history_evidence"].pop("pilot")
            else:
                corpus["test"].pop()
            plan = dict(self.plan, corpus_sha256=digest(corpus),
                        history_sha256=digest(corpus["sources"]["history_evidence"]))
            with self.assertRaises(ValueError):
                self.prepare(plan, corpus=corpus)
        plan = dict(self.plan, synthetic=False)
        with self.assertRaises(ValueError):
            self.prepare(plan)

    def test_review_bridge_and_raw_options(self):
        rows = deepcopy(self.rows)
        rows["mmlu"].append(dict(rows["mmlu"][0], id="bridge", origin="g/0", question="Old 0?"))
        rows["gsm8k"].append(dict(id="spare", origin="g/spare", question="Replacement?"))
        text = "long option with 32 synthetic tokens"
        rows["mmlu"][2]["choices"][0] = text
        rows["mmlu"][3]["choices"][0] = text
        rows["gsm8k"][1]["question"] = text
        rows["mmlu"].append(dict(rows["mmlu"][1], id="spare_m", origin="m/spare", question="New?"))
        rows["gsm8k"].append(dict(id="spare_g", origin="g/spare_g", question="Replacement two?"))
        plan = deepcopy(self.plan)
        for k in rows:
            plan["sources"][k]["questions_sha256"] = digest(rows[k])
        result = self.prepare(plan, rows)
        ids = {r["id"] for r in result["questions"]}
        self.assertFalse({"bridge", "g0", "m3", "g1"} & ids)
        self.assertIn("m2", ids)

    def test_review_rights_and_choices(self):
        plan = deepcopy(self.plan)
        plan["sources"]["mmlu"]["use_rights"] = "prohibited"
        with self.assertRaises(ValueError):
            self.prepare(plan)
        rows = deepcopy(self.rows)
        rows["mmlu"][4]["choices"] = ["A", " a ", "B", "D"]
        plan = deepcopy(self.plan)
        plan["sources"]["mmlu"]["questions_sha256"] = digest(rows["mmlu"])
        with self.assertRaises(ValueError):
            self.prepare(plan, rows)

    def test_review_repin(self):
        prompts = self.prepare()
        for change in (dict(tokens=["answer leaked"]), dict(tokens=[True]), dict(tokens=[42]),
                       dict(answer=1)):
            artifact = deepcopy(prompts)
            artifact["questions"][0].update(change)
            with self.assertRaises(ValueError):
                verify_references(self.refs, artifact, self.plan, plan_sha256=digest(self.plan),
                                  prompts_sha256=digest(artifact))

    def test_review_clean_alias(self):
        rows = deepcopy(self.rows)
        rows["mmlu"].append(dict(rows["mmlu"][0], id="duplicate", origin="different",
                                 choices=list("DCBA")))
        plan = deepcopy(self.plan)
        plan["sources"]["mmlu"]["questions_sha256"] = digest(rows["mmlu"])
        ids = {r["id"] for r in self.prepare(plan, rows)["questions"]}
        self.assertEqual(len({"duplicate", "m0"} & ids), 1)
