"""Compare plain and speculative greedy decode on the original D275 speed panel."""
import argparse
import json
import math
import re
import subprocess
from pathlib import Path
from threading import Timer

from qwen_h64_smoke import D275_FIXTURE_SHA256, cases, ids_sha256, valid_runtime
from serve_qwen_h64 import (CONTROL, D275, DIGESTS, MODEL, evaluation_environment,
                            verify_digest, verify_size)

HISTORY = Path(__file__).resolve().parents[2] / "results/qwen4-caldera/d275.json"


def rates(rows):
    tokens = sum(r["tokens"] for r in rows)
    decode = sum(r["decode_ms"] for r in rows)
    prefill = sum(r["prefill_ms"] for r in rows)
    return dict(tokens=tokens, decode_tps=1000 * tokens / decode,
                including_prefill_tps=1000 * tokens / (prefill + decode))


def parse_reply(case, ids, done, spec):
    n = case["length"]
    if (len(done) != 17 or done[:3] != ["DONE", str(n), "128"] or done[5] != "length"
            or done[8] != "0" or done[14:16] != ["128", "0"]
            or not all(math.isfinite(float(x)) and float(x) > 0 for x in done[3:5])
            or len(ids) != n or not any(ids) or not all(0 <= i < 248320 for i in ids)):
        raise ValueError(f"Invalid fixed-length response for {case['name']}: {done}")
    accepted, offered = map(int, done[6:8])
    windows = int(done[16])
    if (not 0 <= accepted <= offered or not 1 <= windows <= n or
            (not spec and (offered or windows != n))):
        raise ValueError(f"Unexpected speculation counters: {done}")
    return dict(name=case["name"], tokens=n, prefill_ms=float(done[3]), decode_ms=float(done[4]),
                accepted=accepted, offered=offered, windows=windows, sha256=ids_sha256(ids))


def panel(proc, raw, quant, spec):
    def read():
        line = proc.stdout.readline()
        raw.write(line)
        fields = line.decode(errors="replace").split()
        if not fields or fields[0].startswith("ERR"):
            raise ValueError(f"Engine error or EOF: {line!r}")
        return fields

    def send(command):
        proc.stdin.write((command + "\n").encode("ascii"))
        proc.stdin.flush()

    info = {}
    while True:
        fields = read()
        if fields[0] == "READY":
            break
        if fields[0] == "INFO":
            for item in fields[1:]:
                key, sep, value = item.partition("=")
                if sep:
                    info.setdefault(key, set()).add(value)
    expected = dict(quant=quant, spec=str(spec or 1))
    if fields != ["READY", "1024", "stop"] or any(info.get(k) != {v} for k, v in expected.items()):
        raise ValueError(f"Unexpected startup: {fields} {info}")
    status = {k: int(next(iter(info[k]))) for k in ("expert_slots", "spill_experts", "vram_free_mib")}
    rows = []
    for case in cases(D275):  # Same prompts for both packs, including warm-up.
        send(f"GEN {case['length']} temperature=0 " + ",".join(map(str, case["prompt"])))
        ids = []
        while True:
            fields = read()
            if fields[0] == "DONE":
                rows.append(parse_reply(case, ids, fields, spec))
                break
            if fields[0] == "T" and len(fields) == 2:
                ids.append(int(fields[1]))
            elif fields not in (["RESUME", "0"], ["REUSED", "0"]) and fields[0] != "PP":
                raise ValueError(f"Unexpected response: {fields}")
    send("QUIT")
    if proc.stdout.read().strip() or proc.wait():
        raise ValueError("Unexpected output or exit after QUIT")
    if spec and not sum(r["offered"] for r in rows[1:]):
        raise ValueError("No measured draft proposals")
    return dict(spec=spec, **status, warmup=rows[0], measured=rows[1:], **rates(rows[1:]))


def run(folder, command, env, quant, spec, *, evaluate=panel):
    folder.mkdir()
    err = folder / "server.err"
    with err.open("xb") as log, (folder / "server.out").open("xb") as raw, subprocess.Popen(
            command, cwd=Path(command[0]).parents[1], env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=log) as proc:
        timer = Timer(600, proc.kill)
        timer.start()
        try:
            result = evaluate(proc, raw, quant, spec)
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
    log = err.read_text(errors="replace")
    if ("9070 XT" not in log or "10240 ranked pairs" not in log or
            not valid_runtime(re.findall(r"/ runtime (\d+\.\d+)\b", log))):
        raise ValueError("Check GPU, HIP runtime and placement log")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", choices=["uniform", D275], required=True)
    for key in ("engine", "model", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--engine-sha256", required=True)
    parser.add_argument("--drafter", choices=["dflash2", "mtp"], default="dflash2")
    args = parser.parse_args()
    engine, model = args.engine.resolve(), args.model.resolve()
    profile = engine.parents[1] / "data/profiles/qwen4exp-40x256.prof"
    pack = D275 if args.pack == D275 else MODEL
    quant = "Trellis-H64-Mixed-Down" if pack == D275 else "Trellis-H64-2.25"
    env = evaluation_environment(engine)
    verify_digest(engine, args.engine_sha256.lower())
    verify_digest(profile, DIGESTS[CONTROL])
    verify_size(model, pack)
    verify_digest(model, DIGESTS[pack])
    history = json.loads(HISTORY.read_text())["models"][D275 if pack == D275 else "h64"]
    if history["model_sha256"] != DIGESTS[pack]:
        raise ValueError("Wrong historical model")
    flags = ["--max-context", "1024", "--prefill", "256", "--prompt-cache", "0",
             "--ple-io", "direct", "--eos-ids", "248319"]
    base = [str(engine), "--serve", "--model", str(model), "--gpu", "0",
            "--expert-profile", str(profile), *flags]
    args.out.mkdir(parents=True, exist_ok=False)
    runs = []
    report = dict(pack=args.pack, model_sha256=DIGESTS[pack], engine_sha256=args.engine_sha256.lower(),
                  profile_sha256=DIGESTS[CONTROL], prompts_sha256=D275_FIXTURE_SHA256,
                  flags=flags, drafter=args.drafter, runs=runs)
    for leg, spec in zip(("A1", "B1", "B2", "A2"), (0, 8, 8, 0)):
        cmd = base + ["--spec", str(spec)] + (["--drafter", args.drafter] if spec else [])
        print(args.pack, leg, "loading", flush=True)
        result = run(args.out / leg, cmd, env, quant, spec)
        hashes = [r["sha256"] for r in result["measured"]]
        result.update(leg=leg, historical_match=hashes == history["generated_ids_le_i32_sha256"])
        runs.append(result)
        (args.out / leg / "result.json").write_text(json.dumps(result, indent=2))
        print(leg, result["decode_tps"], "historical match", result["historical_match"], flush=True)
    report["pooled"] = {str(s): rates([r for run in runs if run["spec"] == s for r in run["measured"]])
                        for s in (0, 8)}
    report["identical"] = all(len({row["sha256"] for row in group}) == 1 for group in
                              zip(*[[r["warmup"], *r["measured"]] for r in runs], strict=True))
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["pooled"])
    if not report["identical"] or not all(r["historical_match"] for r in runs):
        raise SystemExit("Token mismatch. Inspect the saved runs before interpreting rates.")


if __name__ == "__main__":
    main()
