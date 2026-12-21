"""Synthetic N16 reports. The view catalog is stubbed before fixture generation."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation import seed_report as report
from evaluation.manifest import digest, file_digest, write_once
if __package__:
    from . import test_pilot_report as pilot_fixture
else:
    import test_pilot_report as pilot_fixture


MASK = digest("mask")
CATALOG = dict(status="approved_for_evaluation", approved_view_sha256=digest("fixture"))


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return file_digest(path)


def load(path):
    return json.loads(path.read_bytes())


def split_batches(root, scores, runtime):
    """Recreate the same ordered controls in two batches per original folder."""
    runtime["batch"] = 8
    chunks = []
    reader = report.pilot.w.Reader({}, {}, "Vulkan0", "pci:fake", 151936, report.pilot.VOCAB, {})
    for chunk in scores["chunks"]:
        source = root/chunk["folder"]
        rows = load(source/"records.json")
        manifests = {arm: load(source/f"{arm}.json") for arm in chunk["manifests"]}
        for offset in (0, 8):
            start = int(chunk["folder"])+offset
            folder = root/f"{start:04d}"
            folder.mkdir(exist_ok=True)
            tokens = [f"tokens{i}".encode() for i in range(start, start+8)]
            pins = {}
            for arm, depth in runtime["study"]["layers"].items():
                m = manifests[arm]
                logits = [arm.encode()+t for t in tokens]
                log = pilot_fixture.trace(depth, 8, tokens, logits).replace("n_vocab=2 ", "n_vocab=151936 ")
                path = folder/f"{arm}.log"
                path.write_bytes(log.encode())
                configs = report.pilot.w._configs(log, reader, depth, 8)
                records = [dict(r, config=c) for r, c in zip(m["records"][offset:offset+8], configs)]
                pins[arm] = save(folder/f"{arm}.json", dict(m, records=records,
                                ids_sha256=digest(tokens[0].hex()), log_sha256=file_digest(path)))
            rh = save(folder/"records.json", {k: v[offset:offset+8] for k, v in rows.items()})
            chunks.append(dict(folder=folder.name, manifests=pins, records_sha256=rh))
    scores["chunks"] = chunks


def prepare(root, seed):
    root.mkdir()
    with patch.object(pilot_fixture, "catalog", return_value=CATALOG):
        pilot_fixture.fixture(root)
    runtime = load(root/"runtime.json")
    scores = load(root/"scores.json")
    if seed == 29:
        split_batches(root, scores, runtime)
    hashes = runtime["input_hashes"]
    hashes["source_lock"] = digest(seed)
    runtime["details"] = dict(environment={}, adapter=dict(
        selector="uuid:fixture", reader_name="Vulkan0", reader_ids={"pci": "fake"},
        hip_index=0, hip_ids={"pci": "fake"}, vulkan={"uuid": "fixture", "pci": "fake",
                                                    "budget_bytes": seed*1000}))
    products = {}
    for arm in "DE":
        pin = digest([seed, arm])
        hashes[arm.lower()] = pin
        runtime["study"]["candidate_pins"][arm.lower()] = pin
        products[arm] = dict(sha256=pin, bytes=4547720224, changed_bytes=3, searches=1440,
                             tuples=10240, delta_sha256=digest([pin]), delta_bytes=100)
    scores["study"] = runtime["study"]
    rh = scores["runtime_sha256"] = save(root/"runtime.json", runtime)
    e_kl = {11: 1.5, 29: 2., 47: 1.}[seed]
    scores["pairs"]["bf16_to_e"]["mean_kl"] = e_kl
    for chunk in scores["chunks"]:
        folder = root/chunk["folder"]
        rows = load(folder/"records.json")
        for arm in chunk["manifests"]:
            path = folder/f"{arm}.json"
            meta = load(path)
            meta["runtime_sha256"] = rh
            for r in meta["records"]:
                r["model_sha256"] = hashes[arm]
            if arm == "e":
                log = folder/"e.log"
                raw = log.read_bytes()
                for r, observation in zip(meta["records"], rows["bf16_to_e"], strict=True):
                    old = r["logits_sha256"]
                    new = digest([seed, old])
                    raw = raw.replace(old.encode(), new.encode())
                    r["logits_sha256"] = r["config"]["logits_sha256"] = new
                    observation["candidate_logits_sha256"] = new
                log.write_bytes(raw)
                meta["log_sha256"] = file_digest(log)
            chunk["manifests"][arm] = save(path, meta)
            if arm in ("d", "e"):
                for r in rows["bf16_to_"+arm]:
                    r["candidate_model_sha256"] = hashes[arm]
                    if arm == "e":
                        r["kl_sum"] = 127*e_kl
        chunk["records_sha256"] = save(folder/"records.json", rows)
    archive = root/"archive.json"
    pin = write_once(archive, dict(schema="m05-archive-v1", seed=seed, n=16, rank=8,
        scope="shared_capture_fit_and_materialization_only", quality_measured=False,
        summary_sha256=digest(["summary", seed]), cost_sha256=digest(["cost", seed]),
        manifest_sha256=digest(["manifest", seed]), parent_sha256=hashes["a0"], mask_sha256=MASK,
        products=products))
    return root, save(root/"scores.json", scores), archive, pin


class SeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        cls.entries = {s: prepare(cls.base/str(s), s) for s in (11, 29, 47)}

    def test_complete_recalculation(self):
        out = self.base/"report.json"
        argv = ["--mask-sha256", MASK, "--out", str(out)]
        for seed in (47, 11, 29):
            argv.extend([f"--seed-{seed}", *map(str, self.entries[seed])])
        with patch.object(report.pilot, "catalog", return_value=CATALOG), patch("sys.stdout", io.StringIO()) as stream:
            report.main(argv)
            pin = json.loads(stream.getvalue())["report_sha256"]
        self.assertEqual(pin, file_digest(out))
        data = load(out)
        self.assertEqual(data["schema"], "m05-seeds-v1")
        for seed, expected in (("11", 1.5), ("29", 2.), ("47", 1.)):
            domains = data["seeds"][seed]["domains"]
            self.assertEqual(set(domains), set(report.pilot.w.DOMAINS))
            for block in domains.values():
                self.assertEqual(block["documents"], 64)
                self.assertEqual(block["positions"], 64 * 127)
                self.assertEqual(block["means"]["E"]["kl"], expected)
                self.assertEqual(block["contrasts"]["E/D"]["kl_ratio"]["point"], expected/2)
        self.assertEqual(data["documents"], 256)
        self.assertEqual(data["median_kl_e"], 1.5)
        self.assertEqual(data["kl_e_lt_d_count"], 2)
        self.assertTrue(data["source_lock_changed"])
        self.assertEqual([data["seeds"][str(s)]["batch"] for s in (11, 29, 47)], [16, 8, 16])
        self.assertFalse(data["expansion_authorized"])
        self.assertEqual(data["seeds"]["29"]["contrasts"]["E/D"]["kl_ratio"]["point"], 1.)
        self.assertNotIn("private-document", out.read_text())
        with self.assertRaises(FileExistsError):
            report.run(self.entries, MASK, out)

    def test_search_budget(self):
        _, _, path, _ = self.entries[11]
        original = load(path)
        hashes = {arm.lower(): p["sha256"] for arm, p in original["products"].items()}
        for arm in "DE":
            for key, value in (("searches", 1437), ("tuples", 10241), ("searches", 1440.0)):
                altered = load(path)
                altered["products"][arm][key] = value
                with self.subTest(arm=arm, key=key, value=value), self.assertRaises(ValueError):
                    report._archive(altered, 11, MASK, hashes)
        for count in (1437, 1439, 1443, -3):
            for product in original["products"].values():
                product["searches"] = count
            if count == 1437:  # Both arms retained one fallback block.
                report._archive(original, 11, MASK, hashes)
            else:
                with self.subTest(count=count), self.assertRaises(ValueError):
                    report._archive(original, 11, MASK, hashes)

    def test_archive_pins_and_cell(self):
        root, score, path, pin = self.entries[11]
        with self.assertRaises(ValueError):
            report.build({11: self.entries[11]}, MASK)
        for field, value in (("seed", 29), ("rank", 16), ("n", 16.0), ("mask_sha256", digest("x")),
                             ("parent_sha256", digest("x")), ("quality_measured", 0)):
            data = load(path)
            data[field] = value
            bad = self.base/"bad.json"
            inputs = self.entries | {11: (root, score, bad, save(bad, data))}
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.build(inputs, MASK)
        for idx in (1, 3):
            inputs = list(self.entries[11])
            inputs[idx] = "0"*64
            with self.assertRaises(ValueError):
                report.build(self.entries | {11: inputs}, MASK)
        data = load(path)
        data["products"]["E"]["sha256"] = digest("other")
        with self.assertRaises(ValueError):
            report.build(self.entries | {11: (root, score, bad, save(bad, data))}, MASK)

    def test_fallback_limits_changed_bytes(self):
        _, _, path, _ = self.entries[11]
        for searches, changed, is_parent, valid in (
                (0, 0, True, True), (0, 3, False, False), (3, 16, False, True),
                (3, 17, False, False), (3, False, True, False), (3, -1, False, False),
                (3, 0, False, False), (3, 1, True, False), (3, 0, True, True)):
            data = load(path)
            for p in data["products"].values():
                p.update(searches=searches, changed_bytes=changed)
                if is_parent:
                    p["sha256"] = report.pilot.A0
            hashes = {arm.lower(): p["sha256"] for arm, p in data["products"].items()}
            with self.subTest(searches=searches, changed=changed, is_parent=is_parent):
                if valid:
                    report._archive(data, 11, MASK, hashes)
                else:
                    with self.assertRaises(ValueError):
                        report._archive(data, 11, MASK, hashes)

    def test_positional_comparison(self):
        root, pin, _, _ = self.entries[11]
        scores = load(root/"scores.json")
        runtime = load(root/"runtime.json")
        expected = report._comparison(root, scores, runtime)
        for k in ("source_lock", "d", "e", "reader", "ggml-vulkan.dll", "tokenizer"):
            altered = load(root/"runtime.json")
            altered["input_hashes"][k] = digest("other")
            self.assertEqual(report._comparison(root, scores, altered) == expected,
                             k in ("source_lock", "d", "e"))
        self.assertEqual(report._comparison(root, scores, runtime | {"batch": 8}), expected)
        for key in ("doc_id", "ids_sha256", "teacher_logits_sha256", "candidate_logits_sha256"):
            folder = self.base/"fake"/"0000"
            folder.mkdir(parents=True, exist_ok=True)
            rows = load(root/"0000"/"records.json")
            rows["bf16_to_a0"][0][key] = digest("other")
            chunks = load(root/"scores.json")
            chunks["chunks"][0]["records_sha256"] = save(folder/"records.json", rows)
            with patch.object(report.pilot, "_load", side_effect=lambda path, sha: load(
                    folder/path.name if path.parent.name == "0000" else path)):
                self.assertNotEqual(report._comparison(root, chunks, runtime), expected)

    def test_repeated_logits_require_matching_metrics(self):
        root = self.entries[11][0]
        rows = load(root/"0000"/"records.json")
        for arm in ("d", "e", "a0"):
            for other in ("d", "e", "a0"):
                base = rows["bf16_to_"+arm][0]
                seen = {}
                report._check_metrics(seen, base)
                repeat = dict(base, candidate_model_sha256=rows["bf16_to_"+other][0]["candidate_model_sha256"])
                report._check_metrics(seen, repeat)
                for k in ("kl_sum", "teacher_nll_sum", "candidate_nll_sum", "max_logit_delta",
                          "teacher_hits", "candidate_hits", "top1_agreement"):
                    with self.subTest(arm=arm, other=other, metric=k), self.assertRaises(ValueError):
                        report._check_metrics(seen, dict(repeat, **{k: repeat[k]+1}))
