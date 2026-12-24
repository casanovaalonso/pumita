"""Read the raw, locked H64 replay without launching Caldera or importing its driver."""
import json
from pathlib import Path, PureWindowsPath
import random
from statistics import median
import sys

import numpy as np

from qwen_h64_gate import digest, read_requests, require


def read(path):
    return json.loads(path.read_bytes())


def paired(tenths):
    """Summed tenths of milliseconds per block and arm, both sessions kept together."""
    require(tenths.shape == (8, 2) and (tenths > 0).all(), "Incomplete block times")
    rng = random.Random(9071)
    draws = [[rng.randrange(8) for _ in range(8)] for _ in range(10_000)]
    a, b = tenths[draws].sum(axis=1).T
    return np.percentile(100 * (a / b - 1), [2.5, 97.5]).tolist()


def verify(e):
    lock = read(e / "lock.json")
    files = read(e / "files.json")
    require(len(files) == 192, "Expected 64 triplets")
    for name in ("schedule", "reference", "inputs", "gate"):
        path = e / (name + ".json")
        require(digest(path) == lock["evidence/" + path.name], path.name)
    reference = read(e / "reference.json")
    require(len(reference) == 33 and all(any(ids) for ids in reference.values()), "Bad reference")
    schedule = read(e / "schedule.json")
    require(len(schedule) == 16, "Schedule length")
    starts, counts, times, prefill = [], [], [], []
    totals = np.zeros((2, 8, 2), dtype=np.int64)
    visits = np.zeros_like(totals)
    seen = set()
    modules = read(e / "modules.json")
    for group in schedule:
        s, b = group["session"], group["block"]
        require(group["order"] == ("ABBA" if (b+s) % 2 else "BAAB"), "Unexpected arm order")
        for i, arm in enumerate(group["order"]):
            stem = e / f"s{s}b{b}" / f"{i}{arm}"
            for suffix in (".json", ".out", ".err"):
                p = stem.with_suffix(suffix)
                name = str(PureWindowsPath("evidence", stem.parent.name, p.name))
                require(name not in seen and digest(p) == files[name], name)
                seen.add(name)
            rec = read(stem.with_suffix(".json"))
            require(rec["exit"] == 0 and not rec.get("error") and rec["arm"] == arm, str(stem))
            require(rec["ready"] == ["READY", "1024", "stop"] and all(rec["checks"].values()), "Bad context")
            cmd = rec["cmd"]
            require(rec["hash"] == lock[cmd[0]] and rec["profile"] == lock[cmd[7]], "Hashes")
            require(PureWindowsPath(cmd[7]).name == ("qwen4exp-40x256.prof" if arm == "A"
                    else "qwen4-h64-frequency.prof"), "Profile")
            require(cmd == [cmd[0], "--serve", "--model", cmd[3], "--gpu", "0", "--expert-profile",
                    cmd[7], "--max-context", "1024", "--prompt-cache", "0", "--spec", "0",
                    "--ple-io", "direct", "--eos-ids", "248319"] and cmd[3] in lock, "Command")
            require("runtime 60450.10" in stem.with_suffix(".err").read_text(errors="replace"), "Runtime")
            for dll in ("amdhip64_6.dll", "hipblaslt.dll", "amd_comgr_2.dll"):
                paths = [m for m in rec["modules"] if PureWindowsPath(m).name.lower() == dll]
                require(len(paths) == 1 and modules[paths[0]], dll)
            raw = stem.with_suffix(".out")
            text = raw.read_text()
            require(all(x in text for x in ("gpus=0000:03:00.0", "spill_experts=0 ", "kv=fp16 ",
                    "expert_slots=10240 ", "quant=Trellis-H64-2.25 ", "READY 1024 stop")), "Bad INFO")
            replies, errors = read_requests(raw)
            require(not errors and len(replies) == len(rec["rows"]) == 5, "Reply count")
            starts.append(rec["start"])
            a = int(arm == "B")
            visits[s-1, b, a] += 1
            for j, prompt in enumerate(["warm", *group["prompts"]]):
                r = rec["rows"][j]
                require(r["name"] == prompt and r["valid"] and r["ids"] == replies[j] == reference[prompt],
                        f"{stem} {prompt} ID mismatch")
                if j:
                    d = r["done"]
                    require(len(replies[j]) == 512, prompt)
                    totals[s-1, b, a] += round(float(d[4]) * 10)
                    counts.append(len(replies[j]))
                    times.append((prompt, arm, float(d[4])))
                    prefill.append((arm, float(d[3])))
            require([line.split() for line in text.splitlines() if line.startswith("DONE ")]
                    == [r["done"] for r in rec["rows"]], "Timing mismatch")
    require(starts == sorted(starts) and (visits == 2).all() and len(seen) == 192, "Sequence")
    require(sum(counts) == 131072, "Token count")
    pooled = totals.sum(axis=0)
    rates = 655360000 / pooled.sum(axis=0)
    gains = [100 * (a/b - 1) for a,b in totals.sum(axis=1)]
    ci = paired(pooled)
    verdict = "supported" if ci[0] > 0 and min(gains) > 0 else "regression" if ci[1] < 0 else "inconclusive"
    reported = read(e / "results.json")
    require(np.allclose(ci, reported["interval"], rtol=0, atol=1e-8)
            and np.allclose(rates, reported["rates"]["All"][:2], rtol=0, atol=1e-8)
            and reported["verdict"] == verdict, "Independent result mismatch")
    return dict(verdict=verdict, measured=sum(counts), warm=64*64, rates=rates.tolist(),
                gain=100*(rates[1]/rates[0]-1), interval=ci, session_gains=gains,
                block_seconds=(pooled/10000).tolist(),
                median_decode_ms={arm:median(t for _,k,t in times if k==arm) for arm in "AB"},
                median_prefill_ms={arm:median(t for k,t in prefill if k==arm) for arm in "AB"},
                manifest=digest(e/"files.json"), lock=digest(e/"lock.json"))


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
