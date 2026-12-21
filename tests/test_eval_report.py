"""Synthetic V06 card. No run files, checkpoints or corpus required."""
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluation import pilot_report as pilot, seed_report as seeds
from evaluation.manifest import digest, file_digest, write_once
from evaluation.report import main, render_card


def pins(report):
    return dict(report_sha256=digest(report), mask_sha256=report["mask_sha256"],
                shared_sha256=digest(report["shared"]),
                seeds_sha256={k: digest(v) for k, v in report["seeds"].items()})


def synthetic():
    inputs = {k: digest(k) for k in pilot.INPUTS - {"d", "e", "source_lock"}}
    inputs.update(bf16=pilot.BF16, a0=pilot.A0, tokenizer=pilot.w.TOKENIZER)
    shared = dict(control_records_sha256=digest("controls"), ordered_windows_sha256=digest("windows"),
                  view_sha256=digest("development"), vocab_sha256=pilot.VOCAB,
                  rows_sha256=digest(pilot.w.ROWS), layers=pilot.LAYERS.copy(), fixed_inputs=inputs,
                  adapter_sha256=digest("adapter"), environment_sha256=digest("env"),
                  pilot_reporter_sha256=file_digest(Path(pilot.__file__)),
                  bootstrap=dict(replicates=10000, seed=20261221, unit="paired_document_within_domain",
                                 percentiles=[2.5, 97.5], method="linear", numpy=np.__version__))

    def one(seed, entry, mask, seen):
        domains = {}
        values = []
        for i, domain in enumerate(pilot.w.DOMAINS):
            kl = 0.41 if i == 0 else {11: 0.42, 29: 0.4, 47: 0.39}[seed]
            block = np.tile(np.array([[0, 1], [.38, 1.3], [kl, 1.42], [.4, 1.4]])*127, (64, 1, 1))
            domains[domain] = pilot._summary(block, block)
            values.append(block)
        total = np.concatenate(values)
        summary = pilot._summary(total, total)
        pin_fields = "scores runtime source_lock archive summary manifest cost pilot_summary".split()
        row = dict(seed=seed, batch=8, means=summary["means"], contrasts=summary["contrasts"],
                   domains=domains, kl_e_lt_d=summary["means"]["E"]["kl"] < .4,
                   products_sha256={arm: digest([seed, arm]) for arm in "DE"},
                   **{k+"_sha256": digest([seed, k]) for k in pin_fields})
        return row, shared
    with patch.object(seeds, "_one", side_effect=one):
        report = seeds.build(dict.fromkeys(seeds.SEEDS), digest("mask"))
    return report


class ReportTests(unittest.TestCase):
    def setUp(self):
        stub = patch.object(pilot, "catalog", return_value=dict(
            status="approved_for_evaluation", approved_view_sha256=digest("development")))
        self.catalog = stub.start()
        self.addCleanup(stub.stop)
        self.rows = synthetic()
        self.lock = pins(self.rows)

    def test_require_approved_view(self):
        for field in ("status", "approved_view_sha256"):
            with self.subTest(field=field), patch.dict(self.catalog.return_value, {field: "changed"}):
                with self.assertRaises(ValueError):
                    render_card(self.lock, self.rows)

    def test_fallback_to_a0(self):
        seed = self.rows["seeds"]["11"]
        seed["products_sha256"]["D"] = pilot.A0
        for block in (seed, *seed["domains"].values()):
            block["means"]["D"] = deepcopy(block["means"]["A0"])
            block["contrasts"]["E/D"] = deepcopy(block["contrasts"]["E/A0"])
        seed["contrasts"]["E/D"]["kl_ratio"]["upper"] += 1e-15
        self.assertIn("D matches A0", render_card(pins(self.rows), self.rows))
        seed["contrasts"]["E/D"]["kl_ratio"]["upper"] += .001
        with self.assertRaises(ValueError):
            render_card(pins(self.rows), self.rows)

    def test_both_products_match_a0(self):
        seed = self.rows["seeds"]["11"]
        seed["products_sha256"] = dict(D=pilot.A0, E=pilot.A0)
        for block in (seed, *seed["domains"].values()):
            for arm in ("D", "E"):
                block["means"][arm] = deepcopy(block["means"]["A0"])
            for comparison in block["contrasts"].values():
                for key in ("kl_counts", "ppl_counts"):
                    comparison[key] = dict(ties=block.get("documents", 256), better=0, worse=0)
                for key in ("kl_ratio", "ppl_ratio", "kl_difference", "nll_difference"):
                    comparison[key] = dict.fromkeys(("point", "lower", "upper"), 1. if key.endswith("ratio") else 0.)
        self.rows["median_kl_e"] = self.rows["seeds"]["47"]["means"]["E"]["kl"]
        self.assertIn("E matches A0", render_card(pins(self.rows), self.rows))

    def test_unilateral_sign(self):
        for metric in ("kl_counts", "ppl_counts"):
            for kind in ("better", "ties"):
                report = deepcopy(self.rows)
                seed = report["seeds"]["11"]
                for block in (seed, *seed["domains"].values()):
                    counts = block["contrasts"]["E/D"][metric]
                    counts.update(better=0, worse=0, ties=0)
                    counts[kind] = block.get("documents", 256)
                with self.subTest(metric=metric, kind=kind), self.assertRaises(ValueError):
                    render_card(pins(report), report)

    def test_unilateral_intervals(self):
        for metric in ("kl_ratio", "ppl_ratio", "kl_difference", "nll_difference"):
            neutral = 1. if metric.endswith("ratio") else 0.
            for label in ("E/D", "E/A0"):
                report = deepcopy(self.rows)
                interval = report["seeds"]["11"]["contrasts"][label][metric]
                interval.update(lower=neutral-.2, upper=neutral-.1)
                with self.subTest(metric=metric, label=label), self.assertRaises(ValueError):
                    render_card(pins(report), report)
                interval.update(lower=neutral-1e-15, upper=neutral+.1)
                render_card(pins(report), report)
        for metric in ("kl_ratio", "kl_difference"):
            report = deepcopy(self.rows)
            interval = report["seeds"]["47"]["domains"]["code"]["contrasts"]["E/D"][metric]
            interval["upper"] = 1.2
            with self.subTest(metric=metric, better=True), self.assertRaises(ValueError):
                render_card(pins(report), report)
            report = deepcopy(self.rows)
            interval = report["seeds"]["29"]["domains"]["code"]["contrasts"]["E/D"][metric]
            interval["upper"] += .001
            with self.subTest(metric=metric, ties=True), self.assertRaises(ValueError):
                render_card(pins(report), report)

    def test_identical_products_require_identical_metrics(self):
        seed = self.rows["seeds"]["11"]
        seed["products_sha256"]["E"] = seed["products_sha256"]["D"]
        with self.assertRaises(ValueError):
            render_card(pins(self.rows), self.rows)

    def test_missing_negative_result(self):
        del self.rows["seeds"]["47"]["domains"]["prose_en"]
        with self.assertRaises(ValueError):
            render_card(pins(self.rows), self.rows)

    def test_deterministic_and_complete(self):
        card = render_card(self.lock, self.rows)
        self.assertEqual(card, render_card(self.lock, dict(reversed(list(self.rows.items())))))
        for text in (pilot.A0, pilot.BF16, self.lock["report_sha256"], "32,512", "4,547,720,224",
                     "regression", "1 of 3", "does not establish", "pending", "10,000", "95%", "NumPy"):
            self.assertIn(text, card)
        for k, row in self.rows["seeds"].items():
            self.assertIn("Seed " + k, card)
            for value in row["products_sha256"].values():
                self.assertIn(value, card)
        for domain in pilot.w.DOMAINS:
            self.assertGreaterEqual(card.count(domain), 3)
        self.assertGreaterEqual(card.count("E/D"), 15)
        self.assertGreaterEqual(card.count("E/A0"), 15)

    def test_independent_locks(self):
        for key in self.lock:
            bad = deepcopy(self.lock)
            if key == "seeds_sha256":
                bad[key]["11"] = digest("bad")
            else:
                bad[key] = digest("bad")
            with self.subTest(key=key), self.assertRaises(ValueError):
                render_card(bad, self.rows)
        self.rows["seeds"]["11"]["products_sha256"]["D"] = digest("other")
        self.lock["report_sha256"] = digest(self.rows)
        with self.assertRaises(ValueError):
            render_card(self.lock, self.rows)

    def test_entirely_negative_cell(self):
        source = self.rows["seeds"]["11"]
        for row in self.rows["seeds"].values():
            for key in ("means", "contrasts", "domains", "kl_e_lt_d"):
                row[key] = deepcopy(source[key])
        self.rows.update(kl_e_lt_d_count=0, median_kl_e=source["means"]["E"]["kl"])
        card = render_card(pins(self.rows), self.rows)
        self.assertIn("0 of 3 seeds", card)
        self.assertIn("did not meet", card)
        self.assertIn("cross-projection interactions", card)
        self.assertEqual(card.count("E/D shows a regression in the KL point estimate"), 3)

    def test_modified_bounds_with_renewed_report_hash(self):
        self.rows["seeds"]["47"]["domains"]["code"]["contrasts"]["E/D"]["kl_ratio"]["upper"] += .001
        self.lock["report_sha256"] = digest(self.rows)
        with self.assertRaises(ValueError):
            render_card(self.lock, self.rows)

    def test_wrong_contract_even_rehashed(self):
        prefix = "seeds.29.domains.code."
        for path, replacement in [
            ("schema", None), ("scope", "test"), ("n", 17), ("confirmatory", 0), ("seeds.11", None),
            ("reporter_sha256", digest("old")), ("shared.pilot_reporter_sha256", digest("old")),
            ("shared.bootstrap.numpy", None), ("shared.bootstrap.replicates", 99),
            ("shared.fixed_inputs.a0", digest("wrong")), ("shared.layers.d", 34),
            ("seeds.29.domains", None), ("seeds.11.products_sha256.E", pilot.A0),
            ("seeds.11.means.A0.kl", .1), ("seeds.29.kl_e_lt_d", True),
            ("seeds.47.seed", 29), ("kl_e_lt_d_count", 3), ("expansion_authorized", True),
            (prefix+"documents", 63), (prefix+"contrasts.E/D", None),
            (prefix+"contrasts.E/A0.ppl_ratio.upper", None),
            (prefix+"contrasts.E/A0.kl_difference.lower", 5),
            (prefix+"contrasts.E/D.kl_counts.worse", -1),
            (prefix+"contrasts.E/D.nll_difference.point", 1.),
            (prefix+"means.D.ppl", 42), (prefix+"means.E.kl", True)]:
            report = deepcopy(self.rows)
            obj = report
            *fields, key = path.split(".")
            for field in fields:
                obj = obj[field]
            if replacement is None:
                obj.pop(key)
            else:
                obj[key] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                render_card(pins(report), report)
        self.rows["seeds"]["11"]["contrasts"]["E/D"]["kl_ratio"]["lower"] = float("nan")
        with self.assertRaises(ValueError):
            render_card(self.lock, self.rows)

    def test_cli_write_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, out = root/"seed.json", root/"card.md"
            write_once(data, self.rows)
            argv = ["--report", str(data), "--out", str(out), "--report-sha256", self.lock["report_sha256"],
                    "--mask-sha256", self.lock["mask_sha256"], "--shared-sha256", self.lock["shared_sha256"]]
            for k, pin in self.lock["seeds_sha256"].items():
                argv.extend(["--seed-"+k, pin])
            with patch("sys.stdout", io.StringIO()):
                main(argv)
                self.assertEqual(out.read_bytes(), render_card(self.lock, self.rows).encode())
                with self.assertRaises(FileExistsError):
                    main(argv)
