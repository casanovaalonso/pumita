"""Verify the M05 3x3 N64 fit grid from externally pinned CPU records.

No model, development view, inference, quality estimate or selection decision.
Reuse the V03 preflight for all scored cells. Recompute the rank exclusions
and selector input hashes from the eight pinned NPZ shards per seed.
"""
import argparse
from hashlib import sha256
import io
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import materialize as mat
from evaluation.manifest import digest, file_digest, write_once
from tools.quant_amd.ablation import audit

SEEDS = ("11", "29", "47")
RANKS = ("8", "16", "32")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, pin):
    return mat._json(mat._verified(path, pin))


def sha(array):
    return sha256(array.tobytes()).hexdigest()


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def cost(root, pins, seed, device):
    require(re.fullmatch(r"cost-[a-f0-9]{32}\.json", pins["cost"]), "invalid cost name")
    c = load(root/pins["cost"], pins["cost_sha256"])
    expected = dict(seed=seed, n=64, index_sha256=pins["index_064"], device=device,
                    resumed=True, cached_shards=2, captured_shards=6)
    resources = {"peak_working_set_bytes", "torch_max_memory_reserved_bytes",
                 "torch_max_memory_allocated_bytes", "device_seconds", "wall_seconds"}
    require(set(c) == set(expected) | resources
            and digest({k:c[k] for k in expected}) == digest(expected), "wrong resumed capture")
    ram, reserved, allocated = (c[k] for k in ("peak_working_set_bytes",
        "torch_max_memory_reserved_bytes", "torch_max_memory_allocated_bytes"))
    require(all(type(x) is int and x > 0 for x in (ram, reserved, allocated))
            and reserved >= allocated and all(positive(c[k]) for k in ("device_seconds","wall_seconds"))
            and c["wall_seconds"] >= c["device_seconds"], "bad resumed capture cost")
    return {k:v for k,v in c.items() if k != "device"}


def check_prefix(seen, draw):
    doc = draw["document_id"]
    require(isinstance(doc, str) and doc.strip(), "empty draw ID")
    key = doc, draw["position"]
    require(seen.setdefault(key, draw["prefix_sha256"]) == draw["prefix_sha256"],
            "same document and position with different prefix")


def capture(root, pins, seed, mask, pin, seen):
    old = load(root/"index-016.json", pins["index_016"])
    index = load(root/"index-064.json", pins["index_064"])
    run = load(root/"run.json", index["run_sha256"])
    names = [f"fit-{i:03}.npz" for i in range(8)]
    require(old["run_sha256"] == index["run_sha256"]
            and type(old["n"]) is type(index["n"]) is type(run["seed"]) is int
            and old["n"] == 16 and index["n"] == 64
            and set(index["shards"]) == set(names)
            and old["shards"] == {k:index["shards"][k] for k in names[:2]}
            and run["mask_sha256"] == pin and run["seed"] == seed
            and run["teacher"] == mat.m.REF["bf16_sha256"]
            and run["fit_sha256"] == mask["calibration"]["fit_sha256"]
            and run["x"] == "last_causal_token_H64", "wrong capture or cached prefix")
    charge = cost(root, pins, seed, run["device"])
    docs, draws, gradients, activations = [], [], [], []
    for j, name in enumerate(names):
        raw = mat._verified(root/name, index["shards"][name])
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            meta = mat._json(data["metadata"].item())
            v, x = data["values"], data["activations"]
            require(digest(meta) == data["checksum"].item() and v.dtype == x.dtype == "<f8"
                    and v.shape == (3*mat.COUNT,8,64) and x.shape == (mat.COUNT,8,192)
                    and sha(v) == meta["values_sha256"] and sha(x) == meta["activations_sha256"]
                    and np.isfinite(v).all() and np.isfinite(x).all()
                    and np.array_equal(x[:,:,:64], x[:,:,64:128]), "invalid shard arrays")
        ctx = meta["context"]
        subseed = seed + (j << 33)
        require(ctx["run"] == index["run_sha256"] and type(ctx["seed"]) is int and ctx["seed"] == subseed
                and digest(ctx["units"]) == digest(mask["units"]) and len(meta["draws"]) == 8,
                "wrong shard context")
        docs.append(ctx["documents"])
        rng = np.random.default_rng(subseed)
        for d in meta["draws"]:
            require(type(d["position"]) is int and d["position"] == int(rng.integers(128,255))
                    and type(d["label"]) is int and 0 <= d["label"] < 151936
                    and d["weight"] == .125 and re.fullmatch("[a-f0-9]{64}", d["prefix_sha256"]),
                    "invalid prefix draw")
            check_prefix(seen, d)
            rng.random()
            draws.append(d)
        gradients.append(v.reshape(mat.COUNT,3,8,64).transpose(0,2,1,3).reshape(mat.COUNT,8,192))
        activations.append(x)
    ids = [d["document_id"] for d in draws]
    require(len(set(ids)) == len({d["prefix_sha256"] for d in draws}) == 64, "repeated prefix")
    for n, idx in ((16, old),(64, index)):
        require(idx["draws_sha256"] == digest(dict(seed=seed, draws=[
            dict(d, weight=1/n) for d in draws[:n]])), "draws mismatch")
    common = digest([docs, ids, old["fit_sha256"], index["fit_sha256"],
                     {k:v for k,v in run.items() if k != "seed"}])
    return (index, common, charge, np.concatenate(gradients, axis=1)/8,
            np.concatenate(activations, axis=1))


def ranks(g, x):
    joint = [int(np.linalg.matrix_rank(a)) for a in g]
    blocks = [{k:[int(np.linalg.matrix_rank(b)) for b in np.split(rows, 3, axis=1)]
               for k,rows in (("predictive", gg), ("activation", xx))}
              for gg,xx in zip(g,x,strict=True)]
    return joint, blocks


def check_removed(families, rank):
    # A projection can annihilate a nonzero error. Only the direct bank
    # distinguishes an initially negligible error from a projection fallback.
    original = families["direct"]["outputs_hex"]
    for name, family in families.items():
        removed = [0 if name == "direct" or v is None else rank for v in original]
        require(digest(family["removed_ranks"]) == digest(removed), "wrong projection ranks")


def record_checks(inputs, g, x):
    fixed, source = [], []
    differences = {"B/C":0, "D/E":0}
    for row, gg, xx in zip(inputs.records, g, x, strict=True):
        arms = row["arms"]
        runs = {a:SimpleNamespace(**dict(arms[a], indices=tuple(arms[a]["indices"]),
                    unique_counts=tuple(arms[a]["unique_counts"]))) for a in mat.ARMS}
        audit(runs)
        unit = row["unit"]
        stream = np.random.SeedSequence([inputs.pins.seed, unit["layer"], unit["gate"]["row"],
                                         unit["gate"]["block"], unit["down"]["row"]])
        require(runs["A"].gradient_hash == sha(gg) and runs["A"].activation_hash == sha(xx)
                and runs["A"].seed == int(stream.generate_state(1, dtype=np.uint64)[0]),
                "changed selector inputs")
        check_removed(row["families"], inputs.pins.rank)
        for pair in differences:
            left, right = pair.split("/")
            differences[pair] += arms[left]["payload_hex"] != arms[right]["payload_hex"]
        source.append([row["source_rows_sha256"], arms["A0"]["payload_hex"], runs["A"].original_hash])
        fixed.append([row["diagonal_sha256"], row["families"]["direct"], runs["A"].bank_hash,
                      *[{k:v for k,v in arms[a].items() if k != "rank"} for a in "AB"]])
    return differences, digest(fixed), digest(source)


def cell(folder, pin, rank, expected, index_pin, joint, blocks, mask, g, x):
    s = load(folder/"summary.json", pin)
    missing = [i for i,(j,b) in enumerate(zip(joint,blocks,strict=True))
               if j and min(j,*b["predictive"],*b["activation"]) <= rank]
    require(s["plan_sha256"] == mat.PLAN and s["index_sha256"] == index_pin
            and s["view_sha256"] == mat.development.catalog()["approved_view_sha256"]
            and digest(s["pins"]) == digest(dict(expected, rank=rank))
            and s["quality_measured"] is False and s["scope"] == "fit_selection_only"
            and s["backend"] == "cpu" and digest(s["numerical_ranks"]) == digest(joint)
            and digest(s["block_ranks"]) == digest(blocks)
            and digest(s["deficient_units"]) == digest(missing), "wrong cell or ranks")
    environment = digest({k:s[k] for k in ("sources","torch","numpy","openblas_num_threads","view_sha256")})
    result = dict(status=s["status"], summary_sha256=pin, deficient_units=len(missing))
    if missing:
        require(s["status"] == "omitted_rank" and s["materializable"] is False
                and not ({"records_sha256","audit_sha256","arms"} & s.keys())
                and not any((folder/f).exists() for f in ("records.jsonl","audit.json")),
                "invalid rank omission")
        return result, environment, None, None
    inputs = mat.read_inputs(folder, pin, mask)
    require(positive(s["wall_seconds"]) and type(s["peak_working_set_bytes"]) is int
            and s["peak_working_set_bytes"] > 0, "invalid fit cost")
    differences, fixed, source = record_checks(inputs, g, x)
    result.update(different_units=differences, physical_searches=s["physical_searches"],
                  accepted={a:s["arms"][a]["accepted"] for a in mat.ARMS},
                  wall_seconds=s["wall_seconds"], peak_working_set_bytes=s["peak_working_set_bytes"])
    return result, environment, fixed, source


def build(pins, pins_sha256, runs, mask):
    spec = load(pins, pins_sha256)
    require(set(spec) == {"mask_sha256","seeds"} and set(spec["seeds"]) == set(SEEDS),
            "expected three seeds")
    pin = spec["mask_sha256"]
    units = load(mask/"units.json", pin)
    catalog = mat.development.catalog()
    require(catalog["status"] == "approved_for_evaluation" and len(units["units"]) == mat.COUNT
            and type(units["calibration"]["seed"]) is type(units["calibration"]["n"]) is int
            and units["schema"] == "m04-h64-v1" and units["calibration"]["seed"] == 11
            and units["calibration"]["n"] == 16
            and units["calibration"]["fit_sha256"] == catalog["hashes"]["fit"], "wrong M04 mask")
    common, env, sources, results = set(), set(), set(), {}
    fitted, seen = 0, {}
    for seed in SEEDS:
        entry = spec["seeds"][seed]
        require(set(entry) == {"index_016","index_064","cost","cost_sha256","summaries"}
                and set(entry["summaries"]) == set(RANKS), "expected three ranks")
        directory = runs/f"m05-pilot-{seed}-64-21"
        index, shared, charge, g, x = capture(directory, entry, int(seed), units, pin, seen)
        common.add(shared)
        expected = dict(n=64, seed=int(seed), fit_sha256=index["fit_sha256"],
            draws_sha256=index["draws_sha256"], dev_sha256=catalog["hashes"]["dev"],
            calibration_fit_sha256=catalog["hashes"]["fit"], eligible_units_sha256=pin,
            parent_sha256=mat.m.REF["control_sha256"], bf16_sha256=mat.m.REF["bf16_sha256"])
        joint, blocks = ranks(g,x)
        cells, direct = {}, set()
        for r in RANKS:
            folder = runs/f"m05-cell-{seed}-64-{r}-21"
            cells[r], context, fixed, source = cell(folder, entry["summaries"][r], int(r),
                expected, entry["index_064"], joint, blocks, mask, g, x)
            env.add(context)
            if fixed is not None:
                direct.add(fixed)
                sources.add(source)
                fitted += 1
        require(len(direct) <= 1, "direct banks or A/B results differ across ranks")
        results[seed] = dict(cells=cells, resumed_capture=charge, index_016=entry["index_016"],
            index_064=entry["index_064"], cost_sha256=entry["cost_sha256"],
            min_joint_rank=min(joint), min_block_rank={k:min(min(b[k]) for b in blocks)
                for k in ("predictive","activation")})
    require(len(common) == len(env) == 1 and len(sources) <= 1, "incomparable captures or fits")
    return dict(schema="m05-fit-grid-v1", n=64, quality_measured=False, confirmatory=False,
                pins_sha256=pins_sha256, mask_sha256=pin, seeds=results, fit_cells=fitted,
                omitted_cells=9-fitted, scope="fit_selection_only", per_arm_cost="not_assessed",
                reporter_sha256=file_digest(Path(__file__)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pins","runs","mask","out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--pins-sha256", required=True)
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    summary = build(args.pins, args.pins_sha256, args.runs, args.mask)
    print("report_sha256", write_once(args.out, summary))


if __name__ == "__main__":
    main()
