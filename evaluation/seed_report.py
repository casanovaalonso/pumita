"""M05 development N16/r8. Three fitted pairs on one fixed development view.

Each --seed-N takes RUN_DIR SCORES_SHA256 ARCHIVE_JSON ARCHIVE_SHA256.
The caller supplies the common M04 units.json pin independently. This
summarizes archived identities and paired development scores, not fit costs.
"""
import argparse
import json
from pathlib import Path
from statistics import median

from . import pilot_report as pilot
from .manifest import digest, file_digest, write_once
from .pilot_report import _require, _sha
from .replay import reader_identity


SEEDS = (11, 29, 47)
CONTROL_BYTES = 4_547_720_224


def _archive(data, seed, mask, hashes):
    _require(data["schema"] == "m05-archive-v1"
             and data["scope"] == "shared_capture_fit_and_materialization_only"
             and data["quality_measured"] is False
             and all(type(data[k]) is int and data[k] == v
                     for k, v in (("seed", seed), ("n", 16), ("rank", 8)))
             and data["mask_sha256"] == mask and data["parent_sha256"] == pilot.A0
             and set(data["products"]) == {"D", "E"}, "wrong archive cell or control")
    for k in ("summary_sha256", "manifest_sha256", "cost_sha256"):
        _sha(data[k])
    for arm, product in data["products"].items():
        _require(_sha(product["sha256"]) == hashes[arm.lower()]
                 and type(product["bytes"]) is int and product["bytes"] == CONTROL_BYTES,
                 "archive product mismatch")
        _sha(product["delta_sha256"])
        # 160 triples, 3 blocks each. A fallback retains all three proposal slots.
        searches = product["searches"]
        _require(type(searches) is int and 0 <= searches <= 160 * 3 * 3
                 and searches % 3 == 0 and searches == data["products"]["D"]["searches"]
                 and type(product["tuples"]) is int and product["tuples"] == 160 * 64,
                 "inconsistent D/E search budget")
        # A non-fallback Trellis2 block can change only its 16 code bytes.
        changed = product["changed_bytes"]
        _require(type(changed) is int and 0 <= changed <= 16 * (searches // 3)
                 and (changed == 0) == (product["sha256"] == pilot.A0),
                 "inconsistent D/E payload change")


def _check_metrics(seen, row):
    """Scalar scoring is deterministic for the same tokens and paired logits."""
    key = (row["ids_sha256"], row["teacher_logits_sha256"], row["candidate_logits_sha256"])
    metrics = tuple(row[k] for k in ("count", "kl_sum", "teacher_nll_sum", "candidate_nll_sum",
                                    "teacher_hits", "candidate_hits", "top1_agreement", "max_logit_delta"))
    _require(seen.setdefault(key, metrics) == metrics, "inconsistent metrics for identical logits")


def _comparison(root, scores, runtime, seen=None):
    """Include ordered control records independent of the on-disk batch size."""
    controls = []
    if seen is None:
        seen = {}
    for chunk in scores["chunks"]:
        rows = pilot._load(root/chunk["folder"]/"records.json", chunk["records_sha256"])
        for pair in pilot.PAIRS:
            for record in rows[pair]:
                _check_metrics(seen, record)
        controls.extend(rows["bf16_to_a0"])
    _require(len(controls) == 256, "incomplete controls")
    details = runtime["details"]
    adapter = details["adapter"]
    vk = adapter["vulkan"]
    _require(adapter["reader_name"] == runtime["device"]
             and adapter["selector"] == "uuid:"+vk["uuid"]
             and reader_identity(adapter["reader_ids"], vk) == runtime["identity"],
             "inconsistent physical device")
    # Vulkan memory budget/usage may change while the adapter remains the same.
    physical = {k: adapter[k] for k in ("selector", "reader_name", "reader_ids", "hip_ids", "hip_index")}
    physical["vulkan"] = {k: vk[k] for k in ("uuid", "luid", "pci", "name", "driver", "driver_version")
                          if k in vk}
    fixed = {k: v for k, v in runtime["input_hashes"].items() if k not in ("d", "e", "source_lock")}
    return dict(control_records_sha256=digest(controls),
                ordered_windows_sha256=digest([[r["doc_id"], r["ids_sha256"], r["domain"],
                                                r["teacher_logits_sha256"], r["candidate_logits_sha256"]]
                                               for r in controls]),
                view_sha256=runtime["view_sha256"], vocab_sha256=runtime["vocab_sha256"],
                rows_sha256=digest(runtime["rows"]), layers=runtime["study"]["layers"],
                fixed_inputs=fixed, adapter_sha256=digest(physical),
                environment_sha256=digest(details["environment"]))


def _one(seed, entry, mask, seen):
    directory, score_pin, archive_path, archive_pin = entry
    root = Path(directory)
    scores = pilot._load(root/"scores.json", score_pin)
    runtime = pilot._load(root/"runtime.json", scores["runtime_sha256"])
    archive = pilot._load(Path(archive_path), archive_pin)
    hashes = runtime["input_hashes"]
    _archive(archive, seed, mask, hashes)
    # Reopen every log, manifest and record and recompute the V02/V03 summary.
    summary = pilot.build(root, score_pin)
    fixed = _comparison(root, scores, runtime, seen)
    fixed["bootstrap"] = summary["bootstrap"]
    fixed["pilot_reporter_sha256"] = summary["provenance"]["reporter_sha256"]
    means = summary["means"]
    result = dict(seed=seed, batch=runtime["batch"], scores_sha256=score_pin,
                  runtime_sha256=scores["runtime_sha256"], source_lock_sha256=hashes["source_lock"],
                  archive_sha256=archive_pin, summary_sha256=archive["summary_sha256"],
                  manifest_sha256=archive["manifest_sha256"], cost_sha256=archive["cost_sha256"],
                  products_sha256={k: hashes[k.lower()] for k in "DE"},
                  pilot_summary_sha256=digest(summary), means=means, contrasts=summary["contrasts"],
                  domains=summary["domains"],
                  kl_e_lt_d=means["E"]["kl"] < means["D"]["kl"])
    return result, fixed


def build(entries, mask_sha256):
    """Map integer seeds to tuples (run, scores pin, archive.json, archive pin)."""
    _sha(mask_sha256)
    _require(isinstance(entries, dict) and set(entries) == set(SEEDS)
             and all(type(k) is int for k in entries), "expected seeds 11, 29 and 47")
    results, seen = {}, {}
    common = None
    for seed in SEEDS:
        row, fixed = _one(seed, entries[seed], mask_sha256, seen)
        if common is not None:
            _require(digest(common) == digest(fixed), "incomparable controls, windows or reader")
        common = fixed
        results[str(seed)] = row
    for field in ("scores_sha256", "archive_sha256", "summary_sha256", "manifest_sha256", "cost_sha256"):
        _require(len({r[field] for r in results.values()}) == len(SEEDS), "reused run or fit evidence")
    improved = sum(r["kl_e_lt_d"] for r in results.values())
    return dict(schema="m05-seeds-v1", scope="M05_development_only", confirmatory=False, n=16, rank=8,
                mask_sha256=mask_sha256, documents=256, positions_per_seed=256*127,
                shared=common, seeds=results, reporter_sha256=file_digest(Path(__file__)),
                source_lock_changed=len({r["source_lock_sha256"] for r in results.values()}) > 1,
                median_kl_e=median(r["means"]["E"]["kl"] for r in results.values()),
                kl_e_lt_d_count=improved, two_of_three_quality_only=improved >= 2,
                expansion_authorized=False, per_arm_cost="pending", budget_equality="not_assessed",
                limitations=[
                    "The same 256 documents are evaluated three times. No pooled interval.",
                    "Per-seed intervals resample paired documents conditional on fixed models.",
                    "Archive pins bind product identities. No model or delta bytes are reopened.",
                    "Source-lock changes are disclosed separately from reader and DLL identity.",
                    "No seed selection, noise-floor clearance, cost clearance or expansion decision."])


def run(entries, mask_sha256, out):
    path = Path(out)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    return write_once(path, build(entries, mask_sha256))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for seed in SEEDS:
        parser.add_argument(f"--seed-{seed}", required=True, nargs=4,
                            metavar=("RUN", "SCORES_SHA256", "ARCHIVE_JSON", "ARCHIVE_SHA256"))
    parser.add_argument("--mask-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    entries = {s: getattr(args, f"seed_{s}") for s in SEEDS}
    print(json.dumps({"report_sha256": run(entries, args.mask_sha256, args.out)}))


if __name__ == "__main__":
    main()
