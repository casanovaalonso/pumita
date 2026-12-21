"""V06 internal card for a pinned, complete M05 N16/r8 development cell only.

The caller supplies independent pins of the canonical report, mask, shared
controls and each seed row. This checks aggregate consistency, not raw runs.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

from . import pilot_report as pilot, seed_report
from .manifest import digest, file_digest
from .pilot_report import _require

SEEDS = ("11", "29", "47")
DOMAINS = tuple(pilot.w.DOMAINS)
ARMS = ("BF16", "A0", "D", "E")
PAIRS = ("E/D", "E/A0")
SEED_PINS = ("scores_sha256", "runtime_sha256", "source_lock_sha256", "archive_sha256",
             "summary_sha256", "manifest_sha256", "cost_sha256", "pilot_summary_sha256")


def _pin(value):
    _require(int(pilot._sha(value), 16) != 0, "null SHA-256")
    return value


def _number(x):
    _require(type(x) in (float, int) and math.isfinite(x), "expected finite statistic")
    return x


def _same(x, y):
    _require(math.isclose(_number(x), y, rel_tol=1e-12, abs_tol=1e-14), "inconsistent statistic")


def _shared(data):
    catalog = pilot.catalog()
    _require(catalog.get("status") == "approved_for_evaluation"
             and data["view_sha256"] == catalog.get("approved_view_sha256"),
             "unapproved development view")
    for key in ("control_records_sha256", "ordered_windows_sha256", "view_sha256",
                "adapter_sha256", "environment_sha256"):
        _pin(data[key])
    fixed = data["fixed_inputs"]
    _require(set(fixed) == pilot.INPUTS - {"d", "e", "source_lock"}
             and all(_pin(v) for v in fixed.values())
             and fixed["bf16"] == pilot.BF16 and fixed["a0"] == pilot.A0
             and fixed["tokenizer"] == pilot.w.TOKENIZER and data["vocab_sha256"] == pilot.VOCAB
             and data["rows_sha256"] == digest(pilot.w.ROWS)
             and digest(data["layers"]) == digest(pilot.LAYERS)
             and data["pilot_reporter_sha256"] == file_digest(Path(pilot.__file__)), "wrong controls")
    version = data["bootstrap"]["numpy"]
    _require(isinstance(version, str) and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
             and digest(data["bootstrap"]) == digest(dict(
                 replicates=10000, seed=20261221, unit="paired_document_within_domain",
                 percentiles=[2.5, 97.5], method="linear", numpy=version)), "wrong bootstrap contract")


def _stats(block, count):
    means, contrasts = block["means"], block["contrasts"]
    _require(set(means) == set(ARMS) and set(contrasts) == set(PAIRS), "incomplete comparisons")
    for arm, m in means.items():
        _require(set(m) == {"kl", "nll", "ppl", "ppl_error"} and m["ppl_error"] is None
                 and _number(m["nll"]) >= 0 and _number(m["kl"]) >= 0
                 and (m["kl"] == 0 if arm == "BF16" else m["kl"] > 0), "invalid means")
        _same(m["ppl"], math.exp(m["nll"]))
    for label, c in contrasts.items():
        e, ref = means["E"], means[label.split("/")[1]]
        points = dict(kl_ratio=e["kl"]/ref["kl"], kl_difference=e["kl"]-ref["kl"],
                      ppl_ratio=e["ppl"]/ref["ppl"], nll_difference=e["nll"]-ref["nll"])
        _require(set(c) == set(points) | {"kl_counts", "ppl_counts"}, "missing contrasts")
        for key, point in points.items():
            interval = c[key]
            _require(set(interval) == {"point", "lower", "upper"}
                     and _number(interval["lower"]) <= _number(interval["upper"])
                     and (not key.endswith("ratio") or interval["lower"] > 0), "invalid interval")
            _same(interval["point"], point)
        for key, field, ratio in (("kl_counts", "kl", "kl_ratio"), ("ppl_counts", "nll", "ppl_ratio")):
            counts = c[key]
            _require(set(counts) == {"better", "worse", "ties"}
                     and all(type(x) is int and x >= 0 for x in counts.values())
                     and sum(counts.values()) == count, "invalid document counts")
            # PPL ordering follows NLL. Only one-sided counts constrain a mean.
            if ((not counts["better"] and e[field] < ref[field])
                    or (not counts["worse"] and e[field] > ref[field])):
                _same(e[field], ref[field])
            # Paired resampling preserves any one-sided document ordering.
            # With all ties both bounds must equal the neutral value.
            for metric, neutral in ((field + "_difference", 0.), (ratio, 1.)):
                interval = c[metric]
                if not counts["better"] and interval["lower"] < neutral:
                    _same(interval["lower"], neutral)
                if not counts["worse"] and interval["upper"] > neutral:
                    _same(interval["upper"], neutral)


def _identical_products(products, block):
    pins = dict(products, A0=pilot.A0)
    if pins["D"] == pins["A0"]:
        for field in ("kl", "nll", "ppl"):
            _same(block["means"]["D"][field], block["means"]["A0"][field])
        for key, values in block["contrasts"]["E/D"].items():
            other = block["contrasts"]["E/A0"][key]
            if key.endswith("counts"):
                _require(values == other, "different counts for the same comparator")
            else:
                for field, value in values.items():
                    _same(value, other[field])
    for ref in ("A0", "D"):
        if pins["E"] != pins[ref]:
            continue
        comparison = block["contrasts"]["E/" + ref]
        for key in ("kl_counts", "ppl_counts"):
            _require(comparison[key]["better"] == comparison[key]["worse"] == 0,
                     "different predictions for identical products")
        for key in ("kl_ratio", "ppl_ratio", "kl_difference", "nll_difference"):
            for value in comparison[key].values():
                _same(value, 1. if key.endswith("ratio") else 0.)


def _validate(lock, rows):
    _require(set(lock) == {"report_sha256", "mask_sha256", "shared_sha256", "seeds_sha256"}
             and digest(rows) == _pin(lock["report_sha256"])
             and rows["mask_sha256"] == _pin(lock["mask_sha256"])
             and digest(rows["shared"]) == _pin(lock["shared_sha256"])
             and set(rows["seeds"]) == set(lock["seeds_sha256"]) == set(SEEDS), "wrong report pins")
    _shared(rows["shared"])
    contract = dict(schema="m05-seeds-v1", scope="M05_development_only", confirmatory=False,
                    documents=256, positions_per_seed=32512, n=16, rank=8, expansion_authorized=False,
                    per_arm_cost="pending", budget_equality="not_assessed",
                    reporter_sha256=file_digest(Path(seed_report.__file__)))
    _require(digest({k: rows[k] for k in contract}) == digest(contract)
             and isinstance(rows["limitations"], list) and len(rows["limitations"]) >= 5
             and all(isinstance(s, str) and s.strip() for s in rows["limitations"]), "wrong scope")
    seeds = rows["seeds"]
    controls = {}
    for key in SEEDS:
        row = seeds[key]
        _require(digest(row) == _pin(lock["seeds_sha256"][key])
                 and type(row["seed"]) is int and row["seed"] == int(key)
                 and type(row["batch"]) is int and 4 <= row["batch"] <= 16
                 and all(_pin(row[k]) for k in SEED_PINS)
                 and set(row["domains"]) == set(DOMAINS), "wrong seed or incomplete domains")
        products = row["products_sha256"]
        _require(set(products) == {"D", "E"}
                 and all(_pin(p) != pilot.BF16 for p in products.values()),
                 "wrong products")
        _stats(row, 256)
        blocks = row["domains"]
        for domain in DOMAINS:
            block = blocks[domain]
            _require(type(block["documents"]) is int and block["documents"] == 64
                     and type(block["positions"]) is int and block["positions"] == 64*127,
                     "wrong stratum size")
            _stats(block, 64)
        for domain, block in [("total", row), *blocks.items()]:
            _identical_products(products, block)
            identity = digest([block["means"][k] for k in ("BF16", "A0")])
            _require(controls.setdefault(domain, identity) == identity, "inconsistent controls")
        for arm in ARMS:
            for field in ("kl", "nll"):
                _same(row["means"][arm][field],
                      math.fsum(b["means"][arm][field] for b in blocks.values())/4)
        for label in PAIRS:
            for metric in ("kl_counts", "ppl_counts"):
                for kind, count in row["contrasts"][label][metric].items():
                    _require(count == sum(b["contrasts"][label][metric][kind] for b in blocks.values()),
                             "inconsistent stratified counts")
        _require(row["kl_e_lt_d"] is (row["means"]["E"]["kl"] < row["means"]["D"]["kl"]),
                 "inconsistent direction")
    for field in ("scores_sha256", "archive_sha256", "summary_sha256", "manifest_sha256", "cost_sha256"):
        _require(len({row[field] for row in seeds.values()}) == 3, "reused run")
    improved = sum(row["kl_e_lt_d"] for row in seeds.values())
    changed = len({row["source_lock_sha256"] for row in seeds.values()}) > 1
    _require(type(rows["kl_e_lt_d_count"]) is int and rows["kl_e_lt_d_count"] == improved
             and rows["two_of_three_quality_only"] is (improved >= 2)
             and rows["source_lock_changed"] is changed, "inconsistent decision fields")
    _same(rows["median_kl_e"], median(row["means"]["E"]["kl"] for row in seeds.values()))


def _fmt(value):
    return f"{value:.10g}"


def _interval(c):
    return f"{_fmt(c['point'])} [{_fmt(c['lower'])} to {_fmt(c['upper'])}]"


def _section(key, row):
    blocks = [("Total", row)] + [(d, row["domains"][d]) for d in DOMAINS]
    lines = [f"## Seed {key}", "",
             f"Batch size of {row['batch']} windows. Cells show KL / PPL.", "",
             "| Domain | BF16 | A0 | D | E |", "|---|---:|---:|---:|---:|"]
    for domain, block in blocks:
        cells = [f"{_fmt(m['kl'])} / {_fmt(m['ppl'])}" for m in (block['means'][arm] for arm in ARMS)]
        lines.append(f"| {domain} | " + " | ".join(cells) + " |")
    lines.extend(["", "| Domain | Pair | Δ KL | KL ratio | Δ PPL | PPL ratio | KL lower / tied / higher |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for domain, block in blocks:
        for label in PAIRS:
            c = block["contrasts"][label]
            delta = block["means"]["E"]["ppl"] - block["means"][label[2:]]["ppl"]
            counts = c["kl_counts"]
            lines.append(f"| {domain} | {label} | {_interval(c['kl_difference'])} | "
                         f"{_interval(c['kl_ratio'])} | {_fmt(delta)} | {_interval(c['ppl_ratio'])} | "
                         f"{counts['better']} / {counts['ties']} / {counts['worse']} |")
    lines.append("")
    for label in PAIRS:
        for metric in ("kl", "ppl"):
            worse = [d for d, b in blocks if b["means"]["E"][metric] > b["means"][label[2:]][metric]]
            if worse:
                lines.append(f"- {label} shows a regression in the {metric.upper()} point estimate for " + ", ".join(worse) + ".")
            else:
                lines.append(f"- {label} shows no regression in the {metric.upper()} point estimates.")
    for arm in ("D", "E"):
        if row["products_sha256"][arm] == pilot.A0:
            lines.append(f"- {arm} matches A0 byte for byte according to the file hash.")
        lines.append(f"- GGUF {arm} `{row['products_sha256'][arm]}`")
    lines.extend([f"- Archive `{row['archive_sha256']}`", f"- Scores `{row['scores_sha256']}`",
                  f"- Seed summary `{digest(row)}`", ""])
    return lines


def render_card(lock, rows) -> str:
    """Validate all three seeds before producing any Markdown."""
    try:
        _validate(lock, rows)
    except (TypeError, KeyError, AttributeError, ArithmeticError) as exc:
        raise ValueError("invalid or incomplete development report") from exc
    n = rows["kl_e_lt_d_count"]
    changed = "changed" if rows["source_lock_changed"] else "remained unchanged"
    decision = "met" if n >= 2 else "did not meet"
    shared = rows["shared"]
    lines = [
        "# Dense Qwen3-8B development model card", "",
        f"**E had lower KL than D in {n} of 3 seeds.** Median KL for E was "
        f"{_fmt(rows['median_kl_e'])} nats per target. E {decision} the descriptive criterion of "
        "improvement in at least two seeds. This analysis does not establish superiority or equivalence.",
        "", "## Scope and interpretation", "",
        "This experiment used 16 fitting documents and rank 8. BF16 is the teacher and A0 is FisherPilot. "
        "D and E share candidates across 160 triplets in five layers. D scores three blocks independently. "
        "E includes cross-projection interactions. The complete GGUF files for A0, D and E each occupy 4,547,720,224 bytes.",
        "",
        "All three seeds use the same 256 development documents, 64 per domain. Each 256-token window "
        "contributes 127 targets, for 32,512 targets per seed. The llama.cpp fork loads 34 of 37 layers "
        "on the GPU for BF16 and all 37 for A0, D and E.",
        "",
        "KL is measured from BF16 in nats per target. PPL is the exponential of mean negative log-likelihood. "
        "Differences subtract the comparator from E in the original units. "
        "A positive difference or a ratio above 1 indicates a regression in the point estimate for E.",
        "",
        "Brackets show 95% confidence intervals for Δ KL and both ratios. Only a point estimate is available for Δ PPL. "
        "The paired bootstrap resamples documents within each domain for 10,000 replicates, "
        f"using linearly interpolated 2.5th and 97.5th percentiles, seed 20261221 and NumPy {shared['bootstrap']['numpy']}. "
        "Intervals reflect document variation for each fixed model. Domain results are exploratory. "
        "Each seed has its own intervals.", ""]
    for key in SEEDS:
        lines.extend(_section(key, rows["seeds"][key]))
    lines.extend([
        "## Limitations and provenance", "",
        "The experiment grid remains incomplete. Per-arm cost estimates, budget parity checks, noise margins, "
        "capability tests, certification and independent reproduction for release are pending. "
        "Per-arm latency and memory use are unreported. This analysis does not justify expanding the study.",
        "",
        f"The source inventory hash {changed} across seeds. SHA-256 hashes identify reports and files. "
        "The card checks aggregates without reopening weights or recomputing individual replicates.", "",
        f"- BF16 `{pilot.BF16}`", f"- A0 FisherPilot `{pilot.A0}`",
        f"- Mask `{lock['mask_sha256']}`", f"- Development view `{shared['view_sha256']}`",
        f"- Reader `{shared['fixed_inputs']['reader']}`",
        f"- Shared controls `{lock['shared_sha256']}`", f"- M05 report `{lock['report_sha256']}`",
        f"- Seed reporter `{rows['reporter_sha256']}`",
        f"- Interval reporter `{shared['pilot_reporter_sha256']}`", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for name in ("report-sha256", "mask-sha256", "shared-sha256", "seed-11", "seed-29", "seed-47"):
        parser.add_argument("--"+name, required=True)
    args = parser.parse_args(argv)
    lock = dict(report_sha256=args.report_sha256, shared_sha256=args.shared_sha256,
                mask_sha256=args.mask_sha256,
                seeds_sha256={k: getattr(args, "seed_"+k) for k in SEEDS})
    rows = pilot._load(args.report, args.report_sha256)
    raw = render_card(lock, rows).encode("utf-8")
    with args.out.open("xb") as stream:
        stream.write(raw)
    print(json.dumps({"card_sha256": sha256(raw).hexdigest()}))


if __name__ == "__main__":
    main()
