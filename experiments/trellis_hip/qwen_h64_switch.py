"""Audit an opt-in H64 reader transition without modifying any previous chunk or STQ reader."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

from qwen_bf16_encode import ROOT, digest
import qwen_caldera_eval as reader

WORK = reader.WORK
ORIGINAL = reader.ENGINE
FORK = ROOT/"build/caldera-fast"
PAIRS = WORK/"paired-development"
HERE = Path(__file__).resolve()
WINDOWS = 4


def direct_parity(log):
    for stage in ("SwiGLU", "down"):
        if f"variant=1 vs=old_gpu stage={stage} nonfinite=0 bit_diffs=0 tol_misses=0" not in log:
            return False
    return "variant=1 name=direct route_padding_bitwise=1 strict_cpu=1 strict_old=1" in log


def kernel_evidence(path):
    proof = json.loads(path.read_bytes())
    logs = {name: path.parent/(name+".log") for name in
            ("tests", "pinned-parity", "layer-03", "layer-18", "layer-33")}
    text = {name: p.read_text(errors="replace") for name,p in logs.items()}
    if proof["tests"]["pinned-parity"] or "PASS" not in text["pinned-parity"]:
        raise ValueError("Pinned decoder parity failed")
    # One combined diagnostic test also checks nonselected floating point paths.
    # Judge the direct candidate independently, while retaining every failure.
    for name in ("cpu", "windows", "wmma_layout", "grouped", "pack", "parity"):
        if not re.search(r"trellis_h64_"+name+r"\s*\.+\s+Passed", text["tests"]):
            raise ValueError("Missing or failed test: "+name)
    if not all(direct_parity(text[k]) for k in ("tests", "layer-03", "layer-18", "layer-33")):
        raise ValueError("Missing direct bit parity")
    for layer in ("03", "18", "33"):
        log = text["layer-"+layer]
        if (f"layer-{layer}.bin" not in log or f"layer-{layer}.bf16" not in log
                or "variant=1 name=direct warmup_each=" not in log or "arch=gfx1201" not in log):
            raise ValueError("Unexpected device or missing routed benchmark")
    return dict(proof, exact=True, hashes={k: digest(v) for k,v in logs.items()})


def decision(runs):
    if len(runs) != 4:
        return {"accepted": False}
    a, b, c, d = runs
    baseline, candidate = a["engine_sha256"], b["engine_sha256"]
    if (baseline == candidate or baseline != d["engine_sha256"] or candidate != c["engine_sha256"]
            or not all(math.isfinite(r[k]) and r[k] > 0 for r in runs for k in ("decode_ms", "score_s"))):
        return {"accepted": False}
    exact = all(len({r[k] for r in runs}) == 1 for k in ("rows", "tokens"))
    ratios = {k: (a[k]+d[k])/(b[k]+c[k]) for k in ("decode_ms", "score_s")}
    faster = all(v > 1 for v in ratios.values())
    return dict(accepted=exact and faster, exact=exact, speedup=ratios)


def segment_identity(identity, switch, start):
    if not switch:
        return identity
    if switch["control"] != identity["engine"]:
        raise ValueError("Control reader changed")
    if start < switch["start"]:
        return identity
    return dict(identity, h64_engine=switch["candidate"], transition=switch["receipt"])


def select(path, expected):
    if path.parent != FORK/"bin" or digest(path) != expected:
        raise ValueError("Unexpected H64 candidate or changed binary")
    reader.FORK, reader.ENGINE = FORK, path


def summarize(folder):
    run = json.loads((folder/"run.json").read_bytes())
    gen = run["generation"]
    rows = folder/"rows.bin"
    if (run["model"] != "h64" or run["eval_sha256"] != reader.EVAL or run["start"] != 0
            or run["count"] != WINDOWS or len(gen) != 4 or len(run["scores"]) != WINDOWS
            or rows.stat().st_size != WINDOWS*reader.WINDOW_BYTES
            or any(t["window"] != i or t["reused"] or t["prompt"] != 128
                   or t["generated"] != 64 or len(t["tokens"]) != 64 for i, t in enumerate(gen))):
        raise ValueError("Unexpected H64 benchmark geometry")
    tokens = json.dumps([t["tokens"] for t in gen]).encode()
    return dict(engine_sha256=run["engine_sha256"], rows=digest(rows), tokens=sha256(tokens).hexdigest(),
                decode_ms=math.fsum(t["decode_ms"] for t in gen), score_s=math.fsum(run["scores"]),
                prefill_ms=math.fsum(t["prefill_ms"] for t in gen), peaks=run["peaks"])


def validate_prefix(start, hashes):
    if (not 0 < start < 2048 or start % 64 or len(hashes) != start//64
            or any(digest(PAIRS/name) != hashes[name] for name in
                   (f"chunk-{s:04d}.json" for s in range(0, start, 64)))):
        raise ValueError("Incomplete or changed prefix")


def verify_pack():
    original = json.loads((PAIRS/"chunk-0000.json").read_bytes())["identity"]["packs"]["h64"]
    stat = reader.MODELS["h64"].stat()
    if [stat.st_size, stat.st_mtime_ns] != original:
        raise ValueError("The benchmark pack differs from the original H64 checkpoint")


def benchmark(candidate, out, boundary, evidence):
    import msvcrt
    with (PAIRS/"pairs.lock").open("r+b") as pairs, (WORK/"gpu.lock").open("r+b") as gpu:
        for lock in (pairs, gpu):
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if json.loads((PAIRS/"progress.json").read_bytes())["windows"] != boundary:
            raise ValueError("Unexpected checkpoint boundary")
        prefix = json.loads((WORK/f"pause-{boundary}.json").read_bytes())
        validate_prefix(boundary, prefix)
        control, trial = digest(ORIGINAL), digest(candidate)
        proof = kernel_evidence(evidence)
        if proof["control"] != control or proof["candidate"] != trial or not proof["exact"]:
            raise ValueError("Missing kernel parity")
        out.mkdir(exist_ok=False)
        runs = []
        for label in ("A1", "B1", "B2", "A2"):
            verify_pack()
            if label.startswith("B"):
                select(candidate, trial)
            else:
                reader.FORK, reader.ENGINE = ORIGINAL.parents[1], ORIGINAL
            reader.run("h64", out/label, 0, WINDOWS, True)
            runs.append(summarize(out/label))
            print(label, json.dumps(runs[-1]), flush=True)
        verify_pack()
        result = decision(runs)
        if [r["engine_sha256"] for r in runs] != [control, trial, trial, control]:
            raise ValueError("Reader changed during benchmark")
        receipt = dict(start=boundary, control=control, candidate=trial, executable=candidate.name,
                       prefix=prefix, runs=runs, decision=result, kernel_evidence=proof,
                       evidence=evidence.resolve().relative_to(ROOT).as_posix(),
                       wrapper=digest(HERE), evaluator=digest(HERE.with_name("qwen_caldera_eval.py")))
        with (out/"transition.json").open("x") as f:
            json.dump(receipt, f, indent=2, allow_nan=False)
        print(json.dumps(result), flush=True)


def validate(path):
    raw = path.read_bytes()
    record = json.loads(raw)
    runs = record["runs"]
    gate = decision(runs)
    proof = record["kernel_evidence"]
    if (not gate["accepted"] or gate != record["decision"] or record["wrapper"] != digest(HERE)
            or record["evaluator"] != digest(HERE.with_name("qwen_caldera_eval.py"))
            or record["control"] != digest(ORIGINAL) or record["control"] != runs[0]["engine_sha256"]
            or record["candidate"] != runs[1]["engine_sha256"] or not proof["exact"]
            or proof["candidate"] != record["candidate"] or proof["control"] != record["control"]):
        raise ValueError("H64 reader did not pass the transition checks")
    validate_prefix(record["start"], record["prefix"])
    verify_pack()
    if kernel_evidence(ROOT/record["evidence"]) != proof:
        raise ValueError("Kernel evidence changed")
    for label, saved in zip(("A1", "B1", "B2", "A2"), runs):
        if summarize(path.parent/label) != saved:
            raise ValueError("Changed benchmark results")
    candidate = (FORK/"bin"/record["executable"]).resolve()
    if candidate.parent != FORK/"bin" or digest(candidate) != record["candidate"]:
        raise ValueError("Candidate changed")
    return dict(start=record["start"], control=record["control"], candidate=record["candidate"],
                receipt=sha256(raw).hexdigest(), path=path)


if __name__ == "__main__":
    import msvcrt
    sys.path.insert(0, str(ROOT/"tools"))
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--benchmark", type=Path)
    source.add_argument("--transition", type=Path)
    p.add_argument("--receipt")
    p.add_argument("--evidence", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--count", type=int, default=64)
    args = p.parse_args()
    if args.benchmark:
        if not args.evidence:
            p.error("Supply kernel evidence")
        benchmark(args.benchmark.resolve(), args.out.resolve(), args.start, args.evidence)
    else:
        switch = validate(args.transition)
        if switch["receipt"] != args.receipt:
            p.error("Transition receipt changed")
        if (args.start < switch["start"] or args.start % 64 or args.count != 64
                or args.start+args.count > 2048):
            p.error("Invalid H64 scoring range")
        name = json.loads(args.transition.read_bytes())["executable"]
        select((FORK/"bin"/name).resolve(), switch["candidate"])
        with (WORK/"gpu.lock").open("r+b") as lock:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            reader.run("h64", args.out.resolve(), args.start, args.count, False)
