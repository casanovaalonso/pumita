"""Verify H64 fault injection and bitwise score probes before a scheduled replay."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_requests(path):
    ids, replies, errors = [], [], []
    for line in path.read_text().splitlines():
        if line.startswith("T "):
            ids.append(int(line.split()[1]))
        elif line.startswith("DONE "):
            d = line.split()
            require(int(d[1]) == len(ids) and d[2] == "128" and d[5:9] == ["length", "0", "0", "0"]
                    and d[14:] == ["128", "0", d[1]] and float(d[4]) > 0, line)
            replies.append(ids)
            ids = []
        elif line.startswith("ERR"):
            errors.append(line)
    require(not ids, "Unfinished generation")
    return replies, errors


def verify(folder):
    expected = json.loads((folder / "repeat/evidence/reference.json").read_bytes())
    prompts = ["warm", "English0", "Spanish3", "code7", "math2"]
    reference = [expected[k] for k in prompts]
    require(list(map(len, reference)) == [64, 512, 512, 512, 512], "Invalid reference")
    checks = []
    failures = {"M": "id -1", "C": "id -1", "L": "nonfinite=0 logit0=0.", "N": "nonfinite=248320"}
    for series, order in [("preflight", "HB MBw CAw LBw NAw ZBw YAw HA"), ("logits", "RA PB PA")]:
        for i, code in enumerate(order.split()):
            path = folder / series / f"{i:02}-{code}"
            kind, arm = code[:2]
            rec = json.loads(path.with_suffix(".json").read_bytes())
            replies, errors = read_requests(path.with_suffix(".out"))
            log = path.with_suffix(".err").read_text(errors="replace")
            profile = "qwen4exp-40x256.prof" if arm == "A" else "qwen4-h64-frequency.prof"
            require(rec["sha"] == digest(folder / (kind + ".exe")), f"Executable changed {code}")
            require("9070 XT" in log and "0000:03:00.0" in log and "10240 resident experts" in log
                    and profile + ": 10240 ranked pairs" in log, f"Wrong device or profile {code}")
            if kind in failures:
                ok = rec["exit"] == 1 and not replies and len(errors) == 1 and failures[kind] in errors[0]
            elif kind == "Y":
                ok = (rec["exit"] == 1 and not replies and "graph capture sync:" in log
                      and "READY " not in path.with_suffix(".out").read_text())
            elif kind == "Z":
                ok = rec["exit"] == 0 and not errors and replies == [[0] * 64] and not rec["rows"][0]["ok"]
            else:
                ok = rec["exit"] == 0 and not errors and replies == reference
            require(ok, f"Unexpected result {code}")
            checks.append(dict(case=code, engine=rec["sha"], exit=rec["exit"], errors=errors,
                               tokens=sum(map(len, replies)), stdout=digest(path.with_suffix(".out"))))
    positions = [0, 32, 63]
    winners = [ids[j] for ids in reference for j in positions + ([511] if len(ids) > 64 else [])]
    hashes = {}
    for case in ("00-RA", "01-PB", "02-PA"):
        path = folder / "logits" / (case + ".f32")
        rows = np.fromfile(path, "<f4").reshape(len(winners), 248320)
        require(not np.isnan(rows).any() and np.isfinite(rows.max(axis=1)).all(), "Invalid scores")
        require(rows.argmax(axis=1).tolist() == winners, f"Argmax differs {case}")
        hashes[case] = digest(path)
    require(len(set(hashes.values())) == 1, "Sampled scores differ")
    return dict(checks=checks, score_hashes=hashes, rows=len(winners), values=rows.size,
                prompts=prompts, offsets=positions + [511])


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
