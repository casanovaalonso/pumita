"""Reproduce the fixed-length Qwen4 ABBA decode comparison, then profile both packs."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from qwen_caldera_eval import ENGINE, EVAL, MODELS, ROOT, WORK, digest, receive, request
from qwen_caldera_tasks import bounded, exclusive, file_identity
from serve_qwen_h64 import evaluation_environment

LEGS = ("01-stq", "02-h64", "03-h64", "04-stq", "05-stq-profile", "06-h64-profile")


def validate(r, count):
    if (r["prompt"] != 128 or r["generated"] != count or len(r["tokens"]) != count
            or r["reused"] or r["finish"] != "length" or not r["decode_ms"] > 0):
        raise ValueError(f"Invalid fixed-length request: {r['protocol']}")
    # ID 0 is legal. A whole all-zero reply invalidates this fixed benchmark
    # even if every leg returns the same IDs and a successful DONE.
    if not any(r["tokens"]):
        raise ValueError(f"Invalid all-zero reply ({count} tokens): {r['protocol']}")


def rate(rows):
    return 1000 * sum(r["generated"] for r in rows) / sum(r["decode_ms"] for r in rows)


def reversed_profile(folder):
    source = ENGINE.parents[1] / "data/profiles/qwen4exp-40x256.prof"
    raw = source.read_bytes()
    if np.frombuffer(raw, "<u4", count=5).tolist() != [1, 40, 256, 10240, 10240]:
        raise ValueError("Unexpected expert ranking")
    pairs = np.frombuffer(raw, "<u2", offset=20, count=20480).reshape(-1, 2)
    if sorted(map(tuple, pairs)) != [(l, e) for l in range(40) for e in range(256)]:
        raise ValueError("Expert list is not a permutation")
    # Caldera reads the ranked pairs only. Omit the old, unused inverse index.
    dest = folder / "reversed.prof"
    with dest.open("xb") as f:
        f.write(raw[:20] + pairs[::-1].tobytes())
    return dest


def run(folder, leg, prompts, manifest, engine=ENGINE, profile=None):
    name = leg.split("-")[1]
    # Use a fixed stop ID at the end of the vocabulary and reject early exits.
    args = [str(engine), "--serve", "--model", str(MODELS[name]), "--gpu", "0",
            "--max-context", "1024", "--prompt-cache", "0", "--spec", "0",
            "--ple-io", "direct", "--eos-ids", "248319"]
    if engine != ENGINE or profile:
        args += ["--expert-profile", str(profile or ENGINE.parents[1] / "data/profiles/qwen4exp-40x256.prof")]
    if leg.endswith("-profile"):
        args += ["--profile", "--decode-timing"]
    data = dict(model=name, args=args, eval_sha256=EVAL, engine_sha256=manifest["engine_sha256"],
                model_sha256=manifest["model_sha256"], runs=[])
    print(leg, "loading", flush=True)
    t = perf_counter()
    with (folder / f"{leg}.log").open("xb") as log, subprocess.Popen(
            args, cwd=ENGINE.parents[1], env=evaluation_environment(engine), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log, text=True, encoding="utf-8", errors="replace", bufsize=1) as proc:
        try:
            ready, _ = bounded(proc, receive, "READY")
            if int(ready[1]) != 1024:
                raise RuntimeError(ready)
            data["load_s"] = perf_counter() - t
            requests = [(j, 512) for j in range(4)]
            for i, count in [(4, 64)] + requests:
                r = bounded(proc, request, f"GEN {count} temperature=0", prompts[i])
                if i == 4:
                    data["warmup"] = r
                else:
                    data["runs"].append(r)
                try:
                    validate(r, count)
                except ValueError as exc:
                    path = folder / f"{leg}.invalid.json"
                    with path.open("x", encoding="utf8") as out:
                        json.dump(dict(data, error=str(exc), prompt_index=i), out, indent=2)
                    raise ValueError(f"{leg} prompt {i}: {exc}. See {path}") from exc
                print(leg, i, count, round(rate([r]), 3), flush=True)
            tail, _ = proc.communicate("QUIT\n", timeout=60)
            if proc.returncode or any(s.startswith("ERR") for s in tail.splitlines()):
                raise RuntimeError(f"Engine exit {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill()
    data["decode_tps"] = rate(data["runs"])
    print(leg, "pooled", data["decode_tps"], flush=True)
    with (folder / f"{leg}.json").open("x", encoding="utf8") as out:
        json.dump(data, out, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="qwen4-decode-512")
    parser.add_argument("--legs", nargs="+", choices=LEGS, default=LEGS)
    parser.add_argument("--probe", type=Path, help="Local diagnostic build for extra stage logging")
    parser.add_argument("--reverse", action="store_true", help="Reverse the expert placement ranking")
    args = parser.parse_args()
    engine = args.probe.resolve() if args.probe else ENGINE
    folder = ROOT / "build" / args.out
    folder.mkdir(exist_ok=True)
    profile = reversed_profile(folder) if args.reverse else None
    with exclusive():
        path = WORK / "corpus/eval.i32"
        if digest(path) != EVAL:
            raise ValueError("Wrong prompts")
        prompts = np.fromfile(path, dtype="<i4").reshape(2048, 256)[:5, :128]
        files = [engine, *MODELS.values()]
        ids = file_identity(files)
        engine_hash = digest(engine)
        manifests = {}
        for name, pack in MODELS.items():
            print("Checking", name, flush=True)
            record = ROOT / "build/qwen4-importance/tasks" / name / "run.json"
            m = manifests[name] = json.loads(record.read_text())
            if (not args.probe and m["engine_sha256"] != engine_hash) or m["model_sha256"] != digest(pack):
                raise ValueError(f"Wrong executable or weights for {name}")
            m["engine_sha256"] = engine_hash
        for leg in args.legs:
            run(folder, leg, prompts, manifests[leg.split("-")[1]], engine, profile)
            if file_identity(files) != ids:
                raise RuntimeError("Engine or pack changed")


if __name__ == "__main__":
    main()
