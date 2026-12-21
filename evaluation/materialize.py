"""Materialize selected arms of a pinned M05 fit. No inference or budget claims."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from time import perf_counter

from evaluation import development, matrix as m, overlays
from evaluation.manifest import digest, file_digest, write_once
from tools.quant_amd.resources import peak_working_set

PLAN = "356ca76fa36ab5d50a206f7c5ea3999f4f1f601a33515bbe1d2d726b2240ec6b"
ARMS = tuple(m.METHOD["arms"][1:])
COUNT = len(m.METHOD["pilot_layers"])*m.METHOD["pilot_units_per_layer"]


@dataclass(frozen=True)
class Inputs:
    summary: dict
    mask: dict
    records: tuple[dict, ...]
    pins: m.AuditPins


def _verified(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON field")
    return result


def _json(data):
    return json.loads(data, object_pairs_hook=_unique)


def _audit_pins(summary, audit):
    p = summary["pins"]
    if (p["parent_sha256"] != m.REF["control_sha256"] or p["bf16_sha256"] != m.REF["bf16_sha256"]
            or type(p["rank"]) is not int or type(p["n"]) is not int):
        raise ValueError("Invalid M05 inputs")
    ranks = summary["numerical_ranks"]
    blocks = summary["block_ranks"]
    if not all(type(rows) is list and len(rows) == COUNT for rows in (audit, ranks, blocks)):
        raise ValueError("Incomplete M05 ranks or audit")
    outputs = {a: [] for a in ARMS}
    winners = {a: [] for a in ARMS}
    for block, row in zip(blocks, audit, strict=True):
        if set(block) != {"predictive", "activation"} or set(row) != set(ARMS):
            raise ValueError("Incomplete block or arm evidence")
        for values in block.values():
            if (type(values) is not list or len(values) != 3
                    or any(type(r) is not int or not p["rank"] < r <= min(64, p["n"]) for r in values)):
                raise ValueError("Ineligible projected block rank")
        if block["activation"][0] != block["activation"][1]:
            raise ValueError("Gate and up must share the same activation matrix")
        for arm, entry in row.items():
            if (set(entry) != {"winner", "outputs"} or type(entry["winner"]) is not list
                    or type(entry["outputs"]) is not list or len(entry["outputs"]) != 3):
                raise ValueError("Malformed external unit audit")
            winners[arm].append(tuple(entry["winner"]))
            for value in entry["outputs"]:
                if value is not None and not re.fullmatch("[0-9a-f]{108}", value):
                    raise ValueError("Invalid encoder payload")
                outputs[arm].append(None if value is None else bytes.fromhex(value))
    return m.AuditPins(p["seed"], p["n"], p["rank"], p["fit_sha256"], p["draws_sha256"],
                       p["dev_sha256"], p["calibration_fit_sha256"], p["eligible_units_sha256"],
                       tuple(ranks), {k: tuple(v) for k, v in outputs.items()},
                       {k: tuple(v) for k, v in winners.items()})


def _preflight(inputs):
    """Check all records before publishing arm one. Actual A0 bytes are verified by overlays."""
    summary, mask, records, pins = inputs.summary, inputs.mask, inputs.records, inputs.pins
    if len(records) != COUNT or len(mask["units"]) != COUNT:
        raise ValueError("Incomplete records or mask")
    for arm in ARMS:
        overlays._configuration(pins, mask, arm, COUNT)
    totals = {arm: dict(accepted=0, changed_weights=0, searches=0) for arm in m.METHOD["arms"]}
    physical = 0
    for i, record in enumerate(records):
        if set(record["arms"]) != set(totals):
            raise ValueError("Incomplete M05 arms")
        original = bytes.fromhex(record["arms"]["A0"]["payload_hex"])
        if len(original) != 54:
            raise ValueError("Incomplete A0 unit")
        for arm in ARMS:
            overlays._unit(record, mask["units"][i], arm, summary["pins"], pins, i, original)
            run = record["arms"][arm]
            changed = run["changed_weights"]
            if type(changed) is not int or not 0 <= changed <= 192 or (not run["accepted"] and changed):
                raise ValueError("Invalid changed weight count")
            totals[arm]["accepted"] += int(run["accepted"])
            totals[arm]["changed_weights"] += changed
            totals[arm]["searches"] += run["searches"]
        physical += record["physical_searches"]
    if (digest(totals) != digest(summary["arms"]) or type(summary["physical_searches"]) is not int
            or summary["physical_searches"] != physical):
        raise ValueError("M05 summary totals differ from records")


def read_inputs(fit: Path, summary_sha256: str, mask: Path) -> Inputs:
    """Load one externally pinned CPU fit and independent per-arm callback logs."""
    fit, mask = Path(fit), Path(mask)
    summary = _json(_verified(fit/"summary.json", summary_sha256))
    try:
        plan = _json((m.FISHER/"ablation.json").read_bytes())
        lock = development.catalog()
        sources = summary["sources"]
        required = {name+".py" for name in ("qwen3_fisher_study", "pilot_capture", "pilot_weights",
                    "ablation", "candidates", "recipe", "study", "units", "curvature", "rerank", "resources")}
        if (summary["view_sha256"] != lock["approved_view_sha256"]
                or summary["pins"]["calibration_fit_sha256"] != lock["hashes"]["fit"]
                or summary["pins"]["dev_sha256"] != lock["hashes"]["dev"]
                or not isinstance(sources, dict) or not required.issubset(sources)
                or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
                       or value == "0"*64 for value in (summary["index_sha256"], *sources.values()))):
            raise ValueError("Invalid M05 provenance")
        if (digest(plan) != PLAN or plan["recipe_sha256"] != overlays.RECIPE
                or summary["plan_sha256"] != PLAN or summary["status"] != "fit_only"
                or summary["backend"] != "cpu" or summary["scope"] != "fit_selection_only"
                or summary["quality_measured"] is not False
                or summary["materializable"] is not True or summary["deficient_units"] != []
                or summary["no_signal_keep_q"] != []):
            raise ValueError("Not a materializable M05 pilot fit")
        # Parse exactly the bytes whose hashes we checked, without reopening paths.
        raw = _verified(fit/"records.jsonl", summary["records_sha256"])
        audit = _verified(fit/"audit.json", summary["audit_sha256"])
        units = _verified(mask/"units.json", summary["pins"]["eligible_units_sha256"])
        pins = _audit_pins(summary, _json(audit))
        result = Inputs(summary, _json(units), tuple(_json(line) for line in raw.splitlines()), pins)
        _preflight(result)
        return result
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed M05 fit evidence") from exc


def run(*, fit: Path, summary_sha256: str, mask: Path, parent: Path, out: Path,
        arms) -> dict[str, overlays.Product]:
    """Publish into a fresh directory. Only a final manifest denotes a complete run."""
    start = perf_counter()
    out = Path(out)
    if os.path.lexists(out):
        raise FileExistsError(out)
    if not arms or len(set(arms)) != len(arms) or any(a not in ARMS for a in arms):
        raise ValueError("Expected distinct M05 search arms")
    inputs = read_inputs(fit, summary_sha256, mask)
    out.parent.mkdir(parents=True, exist_ok=True)
    required = len(arms)*m.REF["control_bytes"] + (1 << 20)
    if shutil.disk_usage(out.parent).free < required:
        raise OSError(f"Need {required} free bytes for requested products and manifest")
    out.mkdir()
    products, rows = {}, {}
    for arm in arms:
        before = perf_counter()
        product = overlays.materialize(parent, inputs.mask, inputs.records, arm, out/f"{arm}.gguf",
                                       pins=inputs.pins)
        products[arm] = product
        rows[arm] = dict(file=product.path.name, sha256=product.sha256, bytes=product.path.stat().st_size,
                         changed_bytes=product.changed_bytes, wall_seconds=perf_counter()-before)
    for product in products.values():
        if product.path.is_symlink() or file_digest(product.path) != product.sha256:
            raise ValueError(f"{product.arm} changed before manifest publication")
    manifest = dict(schema="m05-products-v1", scope="materialization_only", quality_measured=False,
                    summary_sha256=summary_sha256, plan_sha256=PLAN,
                    parent_sha256=m.REF["control_sha256"], mask_sha256=inputs.pins.eligible_units_sha256,
                    records_sha256=inputs.summary["records_sha256"], audit_sha256=inputs.summary["audit_sha256"],
                    products=rows, peak_working_set_bytes=peak_working_set(), wall_seconds=perf_counter()-start)
    write_once(out/"manifest.json", manifest)
    return products


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "mask", "parent", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    args = parser.parse_args(argv)
    run(**vars(args))
    print("manifest_sha256", file_digest(args.out/"manifest.json"))


if __name__ == "__main__":
    main()
