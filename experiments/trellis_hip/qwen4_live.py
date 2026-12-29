"""Replay Qwen4-HIP --eval --greedy on one Pumita pack, optionally comparing two MTP builds."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from qwen_spec_abba import run
from qwen_h64_smoke import ids_sha256
from serve_qwen_h64 import (CONTROL, D275, DIGESTS, MODEL, evaluation_environment,
                            verify_digest, verify_size)

# hibobmaster/9070XT-Qwen4-35B-A3B-EXL3 f8f0ee4. Rows: cap, then chat-formatted IDs.
FIXTURE = Path(__file__).with_name("qwen4_live_ids.txt")
EOS = "248044,248046"


def cases():
    names = ("qa", "math", "python", "tool", "thinking")
    lines = FIXTURE.read_text().splitlines()
    for name, line, cap, length in zip(names, lines, (128, 192, 256, 128, 256),
                                       (43, 66, 58, 177, 43), strict=True):
        limit, *prompt = map(int, line.split())
        if limit != cap or len(prompt) != length:
            raise ValueError(f"Bad fixture: {name}")
        yield name, limit, prompt


def parse(name, limit, prompt, ids, done, spec, elapsed):
    n, p = len(ids), str(len(prompt))
    stopped = bool(ids and ids[-1] in (248044, 248046))
    if (len(done) != 17 or done[:3] != ["DONE", str(n), p] or done[8] != "0"
            or done[14:16] != [p, "0"] or not 1 <= n <= limit or elapsed <= 0
            or done[5] != ("stop" if stopped else "length") or (not stopped and n != limit)
            or not all(0 <= i < 248320 for i in ids) or set(ids[:-1]) & {248044, 248046}
            or not all(math.isfinite(float(x)) and float(x) > 0 for x in done[3:5])):
        raise ValueError(f"Invalid response for {name}: {done}")
    accepted, offered = map(int, done[6:8])
    windows = int(done[16])
    if not 0 <= accepted <= offered or not 1 <= windows <= n or (not spec and (offered or windows != n)):
        raise ValueError(f"Unexpected speculation counters: {done}")
    return dict(name=name, prompt=int(p), tokens=n, visible=n-int(stopped), finish=done[5],
                prefill_ms=float(done[3]), decode_ms=float(done[4]), stream_ms=elapsed,
                accepted=accepted, offered=offered, windows=windows, sha256=ids_sha256(ids))


def panel(proc, raw, quant, spec, *, lookup=None, prompts=None):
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
    expected = dict(quant=quant, spec=str(spec or 1), kv="fp16", eos_ids=EOS,
                    expert_slots="10240", spill_experts="0",
                    lookup=str(lookup) if lookup is not None else ("3" if spec else "0"))
    if fields != ["READY", "1024", "stop"] or any(info.get(k) != {v} for k, v in expected.items()):
        raise ValueError(f"Unexpected startup: {fields} {info}")
    status = {k: int(next(iter(info[k]))) for k in ("expert_slots", "spill_experts", "vram_free_mib")}
    rows = []
    for name, limit, prompt in (cases() if prompts is None else prompts):
        send(f"GEN {limit} temperature=0 " + ",".join(map(str, prompt)))
        ids = []
        first = None
        while True:
            fields = read()
            if fields[0] == "DONE":
                elapsed = (perf_counter_ns() - first) / 1e6 if first else 0
                rows.append(parse(name, limit, prompt, ids, fields, spec, elapsed))
                break
            if fields[0] == "T" and len(fields) == 2:
                if first is None:
                    first = perf_counter_ns()
                ids.append(int(fields[1]))
            elif fields not in (["RESUME", "0"], ["REUSED", "0"]) and fields[0] != "PP":
                raise ValueError(f"Unexpected response: {fields}")
    send("QUIT")
    if proc.stdout.read().strip() or proc.wait():
        raise ValueError("Unexpected output or exit after QUIT")
    if spec and not sum(r["offered"] for r in rows):
        raise ValueError("No draft proposals")
    timed = sum(max(0, r["visible"] - 1) for r in rows)
    return dict(spec=spec, **status, measured=rows, timed=timed,
                stream_tps=1000 * timed / sum(r["stream_ms"] for r in rows),
                native_tps=1000 * sum(r["tokens"] for r in rows) / sum(r["decode_ms"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", choices=["uniform", D275], required=True)
    for key in ("engine", "model", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--engine-sha256", required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--candidate-sha256")
    args = parser.parse_args()
    if bool(args.candidate) != bool(args.candidate_sha256):
        parser.error("Supply both candidate path and SHA256")
    model = args.model.resolve()
    pack = D275 if args.pack == D275 else MODEL
    quant = "Trellis-H64-Mixed-Down" if pack == D275 else "Trellis-H64-2.25"
    verify_size(model, pack)
    verify_digest(model, DIGESTS[pack])
    flags = ["--max-context", "1024", "--prefill", "256", "--prompt-cache", "0",
             "--ple-io", "direct", "--eos-ids", EOS]
    runs = []
    fixture = hashlib.sha256(FIXTURE.read_text().encode()).hexdigest()
    report = dict(pack=args.pack, model_sha256=DIGESTS[pack], profile_sha256=DIGESTS[CONTROL],
                  prompts_sha256=fixture, flags=flags, runs=runs)
    args.out.mkdir(parents=True, exist_ok=False)
    for leg in ("A1", "B1", "B2", "A2", "A3", "B3"):
        candidate = args.candidate and leg.startswith("B")
        spec = 8 if args.candidate or leg.startswith("B") else 0
        engine = (args.candidate if candidate else args.engine).resolve()
        sha = (args.candidate_sha256 if candidate else args.engine_sha256).lower()
        profile = engine.parents[1] / "data/profiles/qwen4exp-40x256.prof"
        verify_digest(engine, sha)
        verify_digest(profile, DIGESTS[CONTROL])
        cmd = [str(engine), "--serve", "--model", str(model), "--gpu", "0",
               "--expert-profile", str(profile), *flags, "--spec", str(spec)]
        if spec:
            cmd.extend(["--drafter", "mtp"])
        print(args.pack, leg, "loading", flush=True)
        result = run(args.out / leg, cmd, evaluation_environment(engine), quant, spec, evaluate=panel)
        result.update(leg=leg, engine_sha256=sha)
        runs.append(result)
        print(leg, result["timed"], result["stream_tps"], result["native_tps"], flush=True)
        (args.out / leg / "result.json").write_text(json.dumps(result, indent=2))
    report["median"] = {arm: {k: median(r[k] for r in runs if r["leg"][0] == arm)
                               for k in ("stream_tps", "native_tps")} for arm in "AB"}
    report["identical"] = all(len({row["sha256"] for row in group}) == 1
                              for group in zip(*(r["measured"] for r in runs), strict=True))
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["median"])
    if not report["identical"]:
        raise SystemExit("Token mismatch. Inspect the saved runs before interpreting rates.")


if __name__ == "__main__":
    main()
