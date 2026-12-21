"""Run one predeclared M05 development cell on fit data, with no inference or test access."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.development import load_view
from evaluation.manifest import digest, file_digest, write_once
from quant_amd.pilot_capture import load_capture
from quant_amd.pilot_weights import extract, open_models
from quant_amd.recipe import development_recipe, recipe_sha256
from quant_amd.resources import peak_working_set
from quant_amd.study import StudyPins, study_unit

PLAN = "356ca76fa36ab5d50a206f7c5ea3999f4f1f601a33515bbe1d2d726b2240ec6b"


def _record(teacher, parent, unit, capture, pins):
    g = capture.matrix(unit, pins.n)
    candidate = extract(teacher.tensors, parent.tensors, unit, g, parent.table.numpy(), pins.rank)
    result = study_unit(unit, candidate, capture, pins=pins)
    if (result.unit != unit or result.pins != pins
            or result.diagonal_sha256 != hashlib.sha256(candidate.diagonal.tobytes()).hexdigest()):
        raise ValueError("Substituted pilot inputs")
    # Keep dispatch outputs and selector decisions separately from submitted
    # banks and emitted GGUF bytes. Retain the summary pin outside this folder.
    evidence = {arm: dict(winner=run.indices, outputs=[
        None if raw is None else raw.hex() for raw in result.outputs(arm)])
        for arm, run in result.runs.items()}
    return result.record(), evidence


def _ranks(pilot, n, rank):
    joint, blocks, omitted = [], [], []
    for i, unit in enumerate(pilot.units):
        g, x = pilot.matrix(unit, n), pilot.activations(unit, n)
        joint.append(int(np.linalg.matrix_rank(g)))
        local = {name: [int(np.linalg.matrix_rank(block)) for block in np.split(rows, 3, axis=1)]
                 for name, rows in (("predictive", g), ("activation", x))}
        blocks.append(local)
        if joint[-1] and min(joint[-1], *local["predictive"], *local["activation"]) <= rank:
            omitted.append(i)
    return joint, blocks, omitted


def _sources():
    paths = [Path(__file__)] + [ROOT/"tools"/"quant_amd"/(name+".py") for name in
                               ("pilot_capture", "pilot_weights", "study", "ablation",
                                "candidates", "rerank", "curvature", "recipe", "units", "resources")]
    return {p.name: file_digest(p) for p in paths}


def run_study(recipe_path: Path, out: Path, *, view, mask, mask_sha256, capture,
              index_sha256, teacher, parent, n, seed, rank) -> Path:
    """One fit cell. No summary means no usable result, even if a partial log exists."""
    start = time.perf_counter()
    if out.exists():
        raise FileExistsError(out)
    plan = json.loads(recipe_path.read_bytes())
    recipe = development_recipe()
    if digest(plan) != PLAN or plan["recipe_sha256"] != recipe_sha256(recipe):
        raise ValueError("Unregistered M05 plan")
    data = load_view(view)
    pilot = load_capture(view=data, mask=mask, mask_sha256=mask_sha256, seed=seed, n=n,
                         out=capture, index_sha256=index_sha256)
    ref = recipe["local_reference"]
    pins = StudyPins(seed=seed, n=n, rank=rank, fit_sha256=digest(data["fit"][:n]),
                     draws_sha256=pilot.prefix_hash(n), calibration_fit_sha256=digest(data["fit"]),
                     eligible_units_sha256=mask_sha256, parent_sha256=ref["control_sha256"],
                     bf16_sha256=ref["bf16_sha256"], dev_sha256=digest(data["dev"]))
    pins.check(pilot)
    ranks, blocks, deficient = _ranks(pilot, n, rank)
    report = dict(pins=asdict(pins), index_sha256=index_sha256, plan_sha256=PLAN,
                  numerical_ranks=ranks, block_ranks=blocks, deficient_units=deficient, sources=_sources(),
                  torch=torch.__version__, numpy=np.__version__, view_sha256=digest(data),
                  openblas_num_threads=os.getenv("OPENBLAS_NUM_THREADS"), backend="cpu",
                  scope="fit_selection_only", quality_measured=False)
    out.mkdir(parents=True, exist_ok=False)
    summary = out/"summary.json"
    if deficient:
        write_once(summary, dict(report, status="omitted_rank", materializable=False))
        return summary
    bf, a0 = open_models(teacher, parent)
    path = out/"records.jsonl"
    arms, searches, without_signal, audit = {}, 0, [], []
    with path.open("xb") as stream:
        for i, unit in enumerate(pilot.units):
            record, evidence = _record(bf, a0, unit, pilot, pins)
            audit.append(evidence)
            if record["status"] == "no_signal_keep_Q":
                without_signal.append(i)
            searches += record["physical_searches"]
            for name, row in record["arms"].items():
                totals = arms.setdefault(name, dict(accepted=0, changed_weights=0, searches=0))
                totals["accepted"] += int(row["accepted"])
                totals["changed_weights"] += row.get("changed_weights", 0)
                totals["searches"] += row.get("searches", 0)
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False).encode()+b"\n")
            if (i+1) % 32 == 0:
                print("units", i+1, "seconds", round(time.perf_counter()-start, 2), flush=True)
    if report["sources"] != _sources():
        raise ValueError("Source changed during fit")
    write_once(summary, dict(report, status="fit_only", arms=arms, physical_searches=searches,
                             audit_sha256=write_once(out/"audit.json", audit),
                             materializable=not without_signal,
                             no_signal_keep_q=without_signal, records_sha256=file_digest(path),
                             peak_working_set_bytes=peak_working_set(), wall_seconds=time.perf_counter()-start))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, dest="recipe_path", required=True)
    parser.add_argument("--split", choices=["dev"], required=True)
    for name in ("out", "view", "mask", "capture", "teacher", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("seed", "n", "rank"):
        parser.add_argument("--"+name, type=int, required=True)
    for name in ("mask-sha256", "index-sha256"):
        parser.add_argument("--"+name, required=True)
    options = vars(parser.parse_args())
    del options["split"]
    result = run_study(**options)
    print("summary_sha256", file_digest(result))
