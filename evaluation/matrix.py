"""V03 development plan and independent matched-budget audit, never a model runner."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path
import random
import re
import sys

from evaluation.manifest import digest, file_digest
from tools.quant_amd.recipe import development_recipe, recipe_sha256

ROOT = Path(__file__).resolve().parents[1]
FISHER = ROOT / "experiments/fisher"
M01 = development_recipe()
REF = M01["local_reference"]
METHOD = M01["method"]
WIDTH, INTERMEDIATE = 4096, 12288
PILOT_SHA256 = "c023d5be6e248d8ee1c523dc81658d09e42d5d350f3d6e9f4123f7c577d83b29"


@dataclass(frozen=True)
class AuditPins:
    """Trusted external V01/M04/M05 evidence, supplied separately from both runs.

    Numerical ranks are per 192-column score matrix in mask order. For each
    arm, outputs is a tuple in block order from the independent search log.
    Each entry holds three packed outputs (54 bytes), including duplicates,
    or an explicit None for a recorded M04 fallback. Never infer a fallback
    from duplicates or construct the log from the submitted candidate bank.
    winners holds UnitStudy.runs[arm].indices in mask order (gate, up, down).
    """
    seed: int
    n: int
    rank: int
    fit_sha256: str
    draws_sha256: str
    dev_sha256: str
    calibration_fit_sha256: str
    eligible_units_sha256: str
    numerical_ranks: tuple[int, ...]
    outputs: dict[str, tuple[bytes | None, ...]]
    winners: dict[str, tuple[tuple[int, int, int], ...]]


@dataclass(frozen=True)
class Cost:
    gpu_hours: float
    wall_seconds: float
    peak_ram_bytes: int
    peak_vram_bytes: int


@dataclass(frozen=True)
class AuditRun:
    """One M05 pilot arm. layout maps FFN names to (format, absolute offset, bytes).

    mask is the frozen M04 JSON object. bank concatenates uint8 codes in mask
    order as [160, 3, 4, 18]. searches counts actual Viterbi targets, excluding
    three retained slots per fallback block. tuples counts selector evaluations.
    Input digests refer to ordered examples, teacher draws and dev targets.
    """
    arm: str
    parent: Path
    parent_sha256: str
    model: Path
    layout: dict
    mask: dict
    eligible_units_sha256: str
    bank: bytes
    seed: int
    n: int
    rank: int
    fit_sha256: str
    draws_sha256: str
    dev_sha256: str
    searches: int
    fallback_blocks: int
    tuples: int
    cost: Cost


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _open_parent(path):
    _require(file_digest(path) == REF["control_sha256"], "wrong A0 before parsing")
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    from qwen3_trellis import gguf

    reader = gguf.GGUFReader(path)
    layout = {t.name: (t.tensor_type.name, int(t.data_offset), int(t.n_bytes))
              for t in reader.tensors if re.fullmatch(r"blk\.\d+\.ffn_(gate|up|down)\.weight", t.name)}
    return reader.data, layout


def _open_candidate(path):
    import numpy as np
    return np.memmap(path, mode="r", dtype="u1")


def _layout(layout):
    _require(len(layout) == 108, "unexpected FFN count")
    intervals = []
    for layer, p in product(range(36), METHOD["projections"]):
        name = f"blk.{layer}.ffn_{p}.weight"
        kind, start, size = layout.get(name, (None, None, None))
        fixed = name in REF["fixed_q4_0"]
        _require(kind == ("Q4_0" if fixed else "TRELLIS2")
                 and size == WIDTH * INTERMEDIATE // 64 * (36 if fixed else 18)
                 and 0 <= start < start + size <= REF["control_bytes"], name)
        intervals.append((start, start + size))
    intervals.sort()
    _require(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])), "FFN overlap")
    _require(sum(b-a for a, b in intervals) == REF["ffn_bytes"], "FFN bytes")


def _offsets(mask, layout, pins):
    _require(set(mask) == {"schema", "units", "calibration"} and mask["schema"] == "m04-h64-v1"
             and isinstance(mask["units"], list), "wrong mask schema")
    # M04 freezes one calibration mask across the entire M05 grid. Its seed
    # and document count need not be the ones used by a given search arm.
    calibration = mask["calibration"]
    _require(set(calibration) == {"seed", "n", "fit_sha256", "traces_sha256"}
             and type(calibration["seed"]) is int and calibration["seed"] == 11
             and type(calibration["n"]) is int and calibration["n"] == 16
             and calibration["fit_sha256"] == pins.calibration_fit_sha256,
             "invalid mask provenance")
    layers = METHOD["pilot_layers"]
    count = METHOD["pilot_units_per_layer"]
    _require(len(mask["units"]) == count * len(layers), "wrong unit count")
    offsets = []
    for index, unit in enumerate(mask["units"]):
        _require(set(unit) == {"layer", "gate", "up", "down"}
                 and all(set(unit[p]) == {"row", "block"} for p in METHOD["projections"]),
                 "invalid M04 unit")
        layer = unit["layer"]
        _require(type(layer) is int and layer == layers[index // count]
                 and unit["gate"] == unit["up"]
                 and unit["down"]["block"] == unit["gate"]["row"] % (INTERMEDIATE // 64),
                 "misaligned trio")
        for p in METHOD["projections"]:
            rows, cols = (WIDTH, INTERMEDIATE) if p == "down" else (INTERMEDIATE, WIDTH)
            row, block = unit[p]["row"], unit[p]["block"]
            kind, start, _ = layout[f"blk.{layer}.ffn_{p}.weight"]
            _require(kind == "TRELLIS2" and type(row) is type(block) is int
                     and 0 <= row < rows and 0 <= block < cols // 64, "invalid block")
            offsets.append(start + (row * (cols // 64) + block) * 18)
    _require(len(set(offsets)) == len(offsets), "repeated block")
    return offsets


def _audit_bytes(parent, run, offsets, outputs, winners):
    model = memoryview(_open_candidate(run.model)).cast("B")
    _require(len(model) == len(parent), "total bytes")
    _require(type(run.bank) is bytes and len(run.bank) == len(offsets)*72, "bank shape")
    _require(type(outputs) is tuple and len(outputs) == len(offsets), "incomplete search log")
    _require(sum(o is None for o in outputs) == run.fallback_blocks, "fallback count")
    _require(type(winners) is tuple and len(winners) == len(offsets)//3
             and all(type(t) is tuple and len(t) == 3
                     and all(type(k) is int and 0 <= k < 4 for k in t) for t in winners),
             "missing or invalid M05 winners")
    for i, pos in enumerate(offsets):
        codes = [run.bank[j:j+18] for j in range(i*72, (i+1)*72, 18)]
        chosen = winners[i//3][i%3]
        _require(codes[0] == parent[pos:pos+18]
                 and all(c[:2] == codes[0][:2] for c in codes), "original or scale mismatch")
        # Identical proposals tie exactly. M05 chooses the first index.
        _require(codes.index(codes[chosen]) == chosen and model[pos:pos+18] == codes[chosen],
                 f"{run.arm} block {i} does not match the recorded M05 winner")
        if outputs[i] is None:
            _require(len(set(codes)) == 1, "fallback changed the original")
        else:
            _require(type(outputs[i]) is bytes and outputs[i] == b"".join(codes[1:]),
                     "proposals do not match search log")
    # Compare every other byte, including the tokenizer, alignment padding and trailer.
    start = 0
    for end in sorted(offsets) + [len(parent)]:
        for i in range(start, end, 1 << 20):
            j = min(i + (1 << 20), end)
            _require(bytes(parent[i:j]) == bytes(model[i:j]), f"change outside mask near {i}")
        start = end + 18


def _audit_run(run, offsets):
    _require(run.arm in METHOD["arms"] and run.arm != "A0", "expected a search arm")
    for value, key in [(run.seed, "development_seeds"), (run.rank, "ranks"),
                       (run.n, "n_fit_documents")]:
        _require(type(value) is int and value in METHOD[key], key)
    _require(run.rank < run.n, "rank cannot be below numerical rank")
    for value in (run.fit_sha256, run.draws_sha256, run.dev_sha256,
                  run.mask["calibration"]["fit_sha256"], run.mask["calibration"]["traces_sha256"]):
        _require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)
                 and value != "0"*64, "input digest")
    _require(digest(run.mask) == run.eligible_units_sha256, "mask digest")
    _require(run.dev_sha256 not in (run.fit_sha256, run.mask["calibration"]["fit_sha256"]),
             "development data reused for fit or calibration")
    _require(all(type(x) is int for x in (run.searches, run.fallback_blocks, run.tuples))
             and 0 <= run.fallback_blocks <= len(offsets)
             and run.searches == (len(offsets) - run.fallback_blocks)*3
             and run.tuples == len(offsets)//3 * METHOD["tuples_per_unit"], "search budget")
    c = run.cost
    _require(isinstance(c, Cost) and all(type(x) in (float, int) and math.isfinite(x) and x > 0
                 for x in (c.gpu_hours, c.wall_seconds))
             and c.gpu_hours * 3600 <= c.wall_seconds
             and all(type(x) is int and x > 0 for x in (c.peak_ram_bytes, c.peak_vram_bytes)),
             "cost")


def check_pair(left: AuditRun, right: AuditRun, *, pins: AuditPins | None = None) -> None:
    """Audit two search arms against A0. The untouched product control is the parent."""
    _require(isinstance(pins, AuditPins), "external V01, mask and search pins required")
    _require(left.arm != right.arm, "duplicate arm")
    for key in ("seed", "n", "rank", "fit_sha256", "draws_sha256", "dev_sha256",
                "eligible_units_sha256"):
        expected = getattr(pins, key)
        _require(type(expected) is type(getattr(left, key)) and getattr(left, key) == expected,
                 f"wrong external pin for {key}")
    for key in ("parent", "parent_sha256", "eligible_units_sha256", "seed", "n", "rank",
                "fit_sha256", "draws_sha256", "dev_sha256", "searches", "fallback_blocks", "tuples"):
        _require(getattr(left, key) == getattr(right, key), f"unmatched {key}")
    _require(left.parent_sha256 == REF["control_sha256"], "parent digest")
    _require(digest(left.mask) == pins.eligible_units_sha256, "unregistered mask")
    data, layout = _open_parent(left.parent)
    parent = memoryview(data).cast("B")
    _require(len(parent) == REF["control_bytes"]
             and hashlib.sha256(parent).hexdigest() == REF["control_sha256"], "wrong A0")
    _layout(layout)
    offsets = _offsets(left.mask, layout, pins)
    for run in (left, right):
        _require(digest(run.layout) == digest(layout), "changed FFN layout")
        _audit_run(run, offsets)
    _require(type(pins.numerical_ranks) is tuple and len(pins.numerical_ranks) == len(offsets)//3
             and all(type(r) is int and left.rank < r <= min(192, left.n)
                     for r in pins.numerical_ranks), "ineligible numerical rank")
    for group in METHOD["same_bank"]:
        if left.arm in group and right.arm in group:
            _require(left.bank == right.bank, "different banks")
            _require(pins.outputs.get(left.arm) == pins.outputs.get(right.arm),
                     "different search logs for shared bank")
    for run in (left, right):
        _audit_bytes(parent, run, offsets, pins.outputs.get(run.arm), pins.winners.get(run.arm))


@dataclass(frozen=True)
class RunSpec:
    arm: str
    status: str
    seed: int | None = None
    n: int | None = None
    rank: int | None = None
    promoted: tuple = ()
    source_sha256: str | None = None
    settings: dict | None = None


def build_matrix(recipe: dict) -> list[RunSpec]:
    """Expand a dev-only plan. A status never certifies execution or comparability."""
    registered = json.loads((FISHER / "recipe.json").read_text("utf-8"))
    expected = dict(split="dev", status="plan_only", recipe_sha256=recipe_sha256(registered),
                    pilot_replays=["BF16", "Joint", "SeqPilot", "FisherPilot", "JointPilot"],
                    mask_seeds=list(range(101, 111)), capture=["BF16", "student"],
                    search=["beam4", "exact_fixed_scale"], distillation=[False, True],
                    descriptive=["Q4_K_M", "LookAtMyQuant"])
    _require(digest(recipe) == digest(expected), "unregistered dev matrix")
    pilot = json.loads((ROOT / "results/trellis-amd/qwen3-optimize-pilot.json").read_text("utf-8"))
    _require(digest(pilot) == PILOT_SHA256
             and pilot["FisherPilot"]["sha256"] == REF["control_sha256"]
             and pilot["FisherPilot"]["parent"] == "SeqPilot"
             and pilot["FisherPilot"]["bytes"] == REF["control_bytes"]
             and pilot["BF16"]["bytes"] == 16_388_043_808
             and pilot["BF16"]["sha256"] == REF["bf16_sha256"], "pilot provenance")
    seq = pilot["SeqPilot"]["sha256"]
    runs = []
    for k in recipe["pilot_replays"]:
        settings = dict(bytes=pilot[k]["bytes"], descriptive=True)
        if k == "FisherPilot":
            settings.update(parent_sha256=seq, teacher_sha256=REF["bf16_sha256"])
        runs.append(RunSpec(k, "pending_replay", source_sha256=pilot[k]["sha256"], settings=settings))
    promoted = tuple(REF["fixed_q4_0"])
    runs.append(RunSpec("A0", "pending_replay", promoted=promoted,
                        source_sha256=REF["control_sha256"], settings=dict(M01["algorithm"]["A0"])))
    for arm, seed, n, rank in product(METHOD["arms"][1:], METHOD["development_seeds"],
                                      METHOD["n_fit_documents"], METHOD["ranks"]):
        status = "excluded_rank_ge_n" if rank >= n else "pending_rank_and_P05"
        runs.append(RunSpec(arm, status, seed, n, rank, promoted, REF["control_sha256"],
                            dict(M01["algorithm"][arm])))
    joint = pilot["Joint"]["sha256"]
    # Match tests/qwen3_fisher_control.py: the projection order determines
    # which draws of the seeded generator are assigned to each promotion.
    counts = Counter(name.split(".")[2][4:] for name in promoted)
    for seed in recipe["mask_seeds"]:
        rng = random.Random(seed)
        mask = tuple(f"blk.{layer}.ffn_{p}.weight" for p, k in sorted(counts.items())
                     for layer in rng.sample(range(36), k))
        runs.append(RunSpec("random_mask", "pending", seed, promoted=mask, source_sha256=seq,
                            settings=dict(teacher_sha256=REF["bf16_sha256"], format="Q4_0")))
    for capture, search in product(recipe["capture"], recipe["search"]):
        runs.append(RunSpec("capture", "pending_rows_and_budget", source_sha256=joint,
                            settings=dict(inputs=capture, search=search, fixed_scale=True)))
    for active in recipe["distillation"]:
        runs.append(RunSpec("distill", "pending_steps_and_gains", source_sha256=joint,
                            settings=dict(active=active)))
    runs.append(RunSpec("Q4_K_M", "pending_descriptive", source_sha256=REF["bf16_sha256"]))
    runs.append(RunSpec("LookAtMyQuant", "omitted_same_teacher_and_inputs_unverified"))
    return runs


def _run_id(run):
    if run.arm == "capture":
        return f"capture.{run.settings['inputs']}.{run.settings['search']}"
    if run.arm == "distill":
        return "distill.on" if run.settings["active"] else "distill.off"
    if run.arm == "random_mask":
        return f"random_mask.{run.seed}"
    if run.arm in METHOD["arms"][1:]:
        return f"{run.arm}.seed{run.seed}.n{run.n}.r{run.rank}"
    return run.arm


def _contrasts(runs):
    """Signed terms identify planned differences, never measured effects."""
    rows = []
    cells = set(product(METHOD["development_seeds"], METHOD["n_fit_documents"], METHOD["ranks"]))
    for arm in METHOD["arms"][1:]:
        _require({(r.seed, r.n, r.rank) for r in runs.values() if r.arm == arm} == cells,
                 f"Incomplete grid for {arm}")
    for key, run in runs.items():
        _require(key == _run_id(run), f"Mismatched run ID {key}")
        if run.arm in METHOD["arms"][1:]:
            expected = "excluded_rank_ge_n" if run.rank >= run.n else "pending_rank_and_P05"
            _require(run.status == expected and run.source_sha256 == REF["control_sha256"],
                     f"Unmatched grid status or parent for {key}")
        elif run.arm == "random_mask":
            control = runs["FisherPilot"].settings
            _require(run.source_sha256 == control["parent_sha256"] == runs["SeqPilot"].source_sha256
                     and run.settings["teacher_sha256"] == control["teacher_sha256"] == REF["bf16_sha256"],
                     f"Unmatched promotion inputs for {key}")

    def add(factor, left, right, reason, interpretation="controlled_design", *, omitted=False,
            subtract=None):
        terms = {left: 1, right: -1}
        if subtract:
            terms.update({subtract[0]: -1, subtract[1]: 1})
        _require(terms.keys() <= runs.keys() and sum(terms.values()) == 0, "missing contrast arm")
        rows.append(dict(id=f"{factor}:{left}:{right}", factor=factor, terms=terms,
                         interpretation=interpretation, status="omitted" if omitted else "pending",
                         reason=reason))

    evaluation = M01["evaluation"]
    # Keep every grid cell, including the ones excluded by the rank bound.
    pairs = [(*evaluation["primary_pair"], "joint selection on the same predictive bank"),
             (*evaluation["product_pair"], "product versus frozen FisherPilot without a new search"),
             ("B", "A", "within-block correlations on the same direct bank"),
             ("C", "B", "rank truncation on the same direct bank"),
             ("C", "A", "block approximation versus diagonal on the same direct bank"),
             ("E", "PERM", "cross-block signs on the same predictive bank"),
             ("PERM", "D", "signed cross terms versus block selector on the same predictive bank")]
    controls = {"C": "direct", "RND": "random", "X": "activation"}
    pairs.extend((a, b, f"predictive versus {controls[b]} proposals with block_R")
                 for a, b in evaluation["secondary_pairs"])
    for key, run in runs.items():
        if run.arm != "E":
            continue
        suffix = key[1:]
        omitted = run.status == "excluded_rank_ge_n"
        reason = ("Rank reaches or exceeds N, an upper bound on the joint rank" if omitted
                  else "Requires measured joint and block ranks, V03 checks and P05 budget")
        for a, b, effect in pairs:
            add(f"{a}-{b}", a + suffix, b if b == "A0" else b + suffix,
                f"{effect}. {reason}", "product" if b == "A0" else "controlled_design",
                omitted=omitted)

    historical = [k for k, run in runs.items() if run.status == "pending_replay" and k != "A0"]
    for base, arm in combinations(historical, 2):
        add("historical", arm, base, "Replay required. Historical recipes and sizes can differ",
            "descriptive")
    for key, run in runs.items():
        if run.arm == "random_mask":
            add("bit_allocation", "FisherPilot", key,
                "Fixed versus sampled Q4_0 promotions from SeqPilot and BF16. Verify rows and bytes")
    exact, beam = "exact_fixed_scale", "beam4"
    for source in ("BF16", "student"):
        add("search", f"capture.{source}.{exact}", f"capture.{source}.{beam}",
            "Exact versus beam4 at fixed scales. Match Joint, rows and budget")
    for search in (exact, beam):
        add("capture", f"capture.student.{search}", f"capture.BF16.{search}",
            "Student versus teacher inputs. Match Joint, rows, scales and budget")
    add("interaction", f"capture.student.{exact}", f"capture.student.{beam}",
        "Search difference on student inputs minus the same difference on BF16 inputs",
        subtract=(f"capture.BF16.{exact}", f"capture.BF16.{beam}"))
    add("distillation", "distill.on", "distill.off",
        "Shared Joint parent. Record steps, teacher inputs and gains before comparison")
    add("standard", "Q4_K_M", "A0", "Standard quantization. Match teacher and report size, engine, "
        "quality and cost separately", "descriptive")
    add("published", "LookAtMyQuant", "A0", "Same teacher and inputs not verified",
        "descriptive", omitted=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Print the proposed matrix. No models are executed.")
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=["dev"])
    parser.add_argument("--format", choices=["json", "tsv"], default="json")
    args = parser.parse_args(argv)
    plan = build_matrix(json.loads(args.recipe.read_text("utf-8")))
    runs = {_run_id(r): r for r in plan}
    _require(len(runs) == len(plan), "duplicate run ID")
    rows = _contrasts(runs)
    if args.format == "tsv":
        table = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        table.writeheader()
        for row in rows:
            table.writerow(dict(row, terms=json.dumps(row["terms"], separators=(",", ":"))))
        return
    print(json.dumps(dict(plan_only=True, counts=Counter(r.status for r in plan),
                          runs=[asdict(r) for r in plan], run_ids=list(runs),
                          contrast_counts=Counter(r["status"] for r in rows), contrasts=rows)))


if __name__ == "__main__":
    main()
