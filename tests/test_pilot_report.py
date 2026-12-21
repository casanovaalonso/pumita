"""Synthetic, hash-linked development run. No model or device access."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from evaluation import pilot_report as report
from evaluation import windows as w
from evaluation.development import catalog
from evaluation.manifest import digest, file_digest, write_once
from evaluation.score import _ppl_metrics
if __package__:
    from .test_eval_windows import trace
else:
    from test_eval_windows import trace


def fixture(root):
    models = dict(bf16=report.BF16, a0=report.A0, d=digest("D"), e=digest("E"))
    layers = dict(bf16=34, d=37, e=37, a0=37)
    study = dict(split="dev", confirmatory=False, budget_equality="not_assessed",
                 candidate_pins={k: models[k] for k in ("d", "e")}, identical_candidates=False,
                 include_a0=True, documents=256, layers=layers)
    hashes = {k: digest(k) for k in report.INPUTS} | models | {"tokenizer": w.TOKENIZER}
    runtime = dict(split="dev", diagnostic=False, view_sha256=catalog()["approved_view_sha256"], batch=16,
                   input_hashes=hashes, details={}, vocab_sha256=report.VOCAB,
                   device="Vulkan0", identity="pci:fake", rows=w.ROWS, study=study)
    rh = write_once(root/"runtime.json", runtime)
    reader = w.Reader({}, hashes, "Vulkan0", "pci:fake", 151936, report.VOCAB, {})
    chunks = []
    pairs = {}
    for start in range(0, 256, 16):
        folder = root/f"{start:04d}"
        folder.mkdir()
        manifests, records, meta = {}, {}, {}
        tokens = [f"tokens{i}".encode() for i in range(start, start+16)]
        for arm, depth in layers.items():
            logits = [arm.encode()+t for t in tokens]
            log = trace(depth, 16, tokens, logits).replace("n_vocab=2 ", "n_vocab=151936 ")
            path = folder/f"{arm}.log"
            path.write_bytes(log.encode())
            configs = w._configs(log, reader, depth, 16)
            meta[arm] = [dict(doc_id=f"private-document-{start+i}", rows=w.ROWS,
                              ids_sha256=c["ids_sha256"], vocab_size=151936,
                              vocab_sha256=report.VOCAB, model_sha256=models[arm], config=c,
                              logits_sha256=c["logits_sha256"]) for i, c in enumerate(configs)]
            manifests[arm] = write_once(folder/f"{arm}.json", dict(
                runtime_sha256=rh, log_sha256=file_digest(path), ids_sha256=digest(tokens[0].hex()),
                records=meta[arm]))
        for arm, kl, nll in (("d", 2, 4), ("e", 1, 3), ("a0", 0, 3)):
            name = "bf16_to_"+arm
            records[name] = [dict(doc_id=row["doc_id"], ids_sha256=row["ids_sha256"],
                                  vocab_size=151936, vocab_sha256=report.VOCAB,
                                  teacher_model_sha256=models["bf16"], candidate_model_sha256=models[arm],
                                  teacher_logits_sha256=meta["bf16"][i]["logits_sha256"],
                                  candidate_logits_sha256=row["logits_sha256"],
                                  domain=w.DOMAINS[i % 4], count=127, kl_sum=127.*kl,
                                  teacher_nll_sum=381., candidate_nll_sum=127.*nll,
                                  teacher_hits=0, candidate_hits=0, top1_agreement=127,
                                  max_logit_delta=1.) for i, row in enumerate(meta[arm])]
            pairs[name] = dict(documents=256, count=256*127, mean_kl=float(kl),
                               teacher_mean_nll=3., candidate_mean_nll=float(nll),
                               top1_agreement=1., teacher_accuracy=0., candidate_accuracy=0.,
                               max_logit_delta=1., **_ppl_metrics(3., float(nll)))
        chunks.append(dict(folder=folder.name, manifests=manifests,
                           records_sha256=write_once(folder/"records.json", records)))
    return write_once(root/"scores.json", dict(runtime_sha256=rh, chunks=chunks,
                                               pairs=pairs, study=study))


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.pin = fixture(cls.root)

    def test_summary(self):
        out = self.root/"report.json"
        p = subprocess.run([sys.executable, "-B", "-m", "evaluation.pilot_report",
                            "--run", str(self.root), "--scores-sha256", self.pin, "--out", str(out)],
                           check=True, stdout=subprocess.PIPE, text=True)
        self.assertEqual(json.loads(p.stdout)["report_sha256"], file_digest(out))
        r = json.loads(out.read_bytes())
        self.assertNotIn("private-document", out.read_text())
        self.assertFalse(r["confirmatory"])
        self.assertEqual(r["documents"], 256)
        self.assertEqual(r["positions"], 32512)
        self.assertEqual(r["provenance"]["scores_sha256"], self.pin)
        self.assertEqual(r["domains"]["code"]["documents"], 64)
        d = r["contrasts"]["E/D"]
        self.assertEqual(d["kl_ratio"]["lower"], .5)
        self.assertEqual(d["kl_ratio"]["upper"], .5)
        self.assertEqual(d["kl_counts"]["better"], 256)
        self.assertAlmostEqual(d["ppl_ratio"]["point"], math.exp(-1))
        zero = r["contrasts"]["E/A0"]
        self.assertIsNone(zero["kl_ratio"]["point"])
        self.assertEqual(zero["kl_ratio"]["reason"], "zero_point_denominator")
        self.assertEqual(zero["ppl_counts"]["ties"], 256)
        with self.assertRaises(FileExistsError):
            report.run(self.root, self.pin, out)

    def test_scenario_from_verified_run(self):
        result = report.build(self.root, self.pin, power_trials=3)
        sim = result["kl_design"]
        self.assertNotIn("private-document", json.dumps(sim))
        self.assertEqual(set(sim), {"E/D", "E/A0"})
        self.assertEqual(sim["E/D"]["passed"], 3)
        self.assertEqual(sim["E/D"]["bootstrap"], 10000)
        self.assertEqual(sim["E/D"]["scope"], "conditional_design_scenario")
        for domain in w.DOMAINS:
            s = sim["E/D"]["strata"][domain]
            self.assertEqual((s["observed"], s["target"]), (64, 256))
            self.assertEqual(s["paired_mean"], -1.)
        self.assertIsNone(sim["E/A0"]["probability"])
        self.assertEqual(sim["E/A0"]["undefined"], 3)
        with self.assertRaises(ValueError):
            report.build(self.root, "0"*64, power_trials=1)
        with self.assertRaises(ValueError):
            report.build(self.root, self.pin, power_trials=0)

    def test_stratified_intervals(self):
        rows = []
        for index, domain in enumerate(sorted(w.DOMAINS)):
            for i in range(64):
                row = {}
                for arm, value in (("e", 1+i%2), ("d", 1+index), ("a0", int(i == 0))):
                    row[arm] = dict(doc_id=f"private-{index}-{i:02}", domain=domain,
                                    kl_sum=value*127, candidate_nll_sum=value*127, teacher_nll_sum=127)
                rows.append(row)
        r = report._bootstrap(reversed(rows))
        rng = np.random.default_rng(20261221)
        means = np.mean([1+(rng.integers(64, size=(10000, 64)) % 2).mean(axis=1)
                         for _ in range(4)], axis=0)
        d = r["contrasts"]["E/D"]
        self.assertAlmostEqual(d["kl_ratio"]["point"], 1.5/2.5)
        self.assertEqual(d["kl_counts"], dict(better=160, worse=32, ties=64))
        self.assertAlmostEqual(d["kl_ratio"]["lower"], np.percentile(means/2.5, 2.5))
        self.assertAlmostEqual(d["ppl_ratio"]["upper"], np.percentile(np.exp(means-2.5), 97.5))
        a = r["contrasts"]["E/A0"]["kl_ratio"]
        self.assertEqual(a["point"], 96)
        self.assertEqual(a["reason"], "zero_bootstrap_denominator")
        self.assertIsNone(a["lower"])

    def test_hash_chain(self):
        with self.assertRaises(ValueError):
            report.build(self.root, "0"*64)
        for rel in ("runtime.json", "0000/records.json", "0000/d.json", "0000/a0.log"):
            path = self.root/rel
            original = path.read_bytes()
            try:
                path.write_bytes(original+b" ")
                with self.assertRaises(ValueError):
                    report.build(self.root, self.pin)
            finally:
                path.write_bytes(original)

    def test_unapproved_view(self):
        runtime = json.loads((self.root/"runtime.json").read_bytes())
        runtime["view_sha256"] = digest("unapproved")
        with self.assertRaisesRegex(ValueError, "view"):
            report._reader(runtime, runtime["study"])

    def test_impossible_top1_counts(self):
        scores = json.loads((self.root/"scores.json").read_bytes())
        runtime = json.loads((self.root/"runtime.json").read_bytes())
        reader = report._reader(runtime, runtime["study"])
        chunk = scores["chunks"][0]
        folder = self.root/chunk["folder"]
        batches = report._manifests(folder, chunk, scores["runtime_sha256"], reader, 16)
        path = folder/"records.json"
        original = path.read_bytes()
        try:
            for t, c, a in [(0, 127, 127), (125, 125, 122)]:
                data = json.loads(original)
                for rows in data.values():
                    rows[0].update(teacher_hits=t, candidate_hits=c, top1_agreement=a)
                path.write_bytes(json.dumps(data).encode())
                chunk["records_sha256"] = file_digest(path)
                with self.assertRaisesRegex(ValueError, "top1"):
                    list(report._observations(folder, chunk, batches, 0, 16))
        finally:
            path.write_bytes(original)

    def test_extreme_loss_preserves_log_scale(self):
        values = np.ones((64, 4, 2))
        values[:, 2, 1] = 127001.
        with np.errstate(all="raise"):
            result = report._summary(values, values)
        self.assertIsNone(result["means"]["E"]["ppl"])
        self.assertEqual(result["means"]["E"]["ppl_error"], "fp64_overflow")
        delta = result["contrasts"]["E/D"]
        self.assertEqual(delta["nll_difference"]["point"], 1000)
        self.assertIsNone(delta["ppl_ratio"]["point"])
        self.assertIsNone(delta["ppl_ratio"]["upper"])
        self.assertEqual(delta["ppl_ratio"]["reason"], "fp64_overflow")

    def test_subnormal_ppl_ratio(self):
        with np.errstate(all="raise"):
            result = report._ppl_interval(-720., np.array([-721., -720., -719.]))
        self.assertTrue(0 < result["lower"] < result["point"] < result["upper"])

    def test_rehashed_mismatches(self):
        p, q = self.root/"scores.json", self.root/"0000"/"records.json"
        scores, records = p.read_bytes(), q.read_bytes()
        try:
            for field, value in (("count", 126), ("ids_sha256", digest("other")),
                                 ("candidate_model_sha256", digest("other")),
                                 ("teacher_hits", 1), ("domain", "code"),
                                 ("doc_id", "private-document-2"), ("kl_sum", -1.)):
                data, rows = json.loads(scores), json.loads(records)
                rows["bf16_to_e"][0][field] = value
                q.write_bytes(json.dumps(rows).encode())
                data["chunks"][0]["records_sha256"] = file_digest(q)
                p.write_bytes(json.dumps(data).encode())
                with self.subTest(field=field), self.assertRaises(ValueError):
                    report.build(self.root, file_digest(p))
            data = json.loads(scores)
            q.write_bytes(records)
            data["pairs"]["bf16_to_e"]["mean_kl"] = 0.
            p.write_bytes(json.dumps(data).encode())
            with self.assertRaises(ValueError):
                report.build(self.root, file_digest(p))
        finally:
            p.write_bytes(scores)
            q.write_bytes(records)
