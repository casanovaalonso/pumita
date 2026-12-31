"""Audit archived aggregates and run CPU codec checks without downloading any models."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from codec import direct, encode, repack, unpack
from sensitivity import assign, choose

RESULTS = Path(__file__).resolve().parents[2] / "results" / "trellis-u2"


def read(name):
    return json.loads((RESULTS / name).read_bytes())


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_runs():
    report = read("comparison.json")
    data = rows("measurements.csv")
    assert len(data) == 1044
    assert hashlib.sha256((RESULTS / "measurements.csv").read_bytes()).hexdigest() == report["csv"]
    quality = report["quality"]
    assert len(quality["windows"]) == 32 and quality["positions"] == 4064
    for name in ("reference", "candidate"):
        ppl = math.exp(mean(w["nll_" + name] for w in quality["windows"]))
        assert math.isclose(ppl, quality["ppl_" + name])
        print(name, "PPL", round(ppl, 5))
    for kind, n in (("human", 164), ("stream", 5)):
        prompts = None
        outputs = {}
        for key, stats in report[kind]["rates"].items():
            arm = key.split("-")[1]
            rates = []
            combined = []
            for suffix in [""] if kind == "human" else ["1", "2"]:
                group = [r for r in data if r["kind"] == kind and r["tag"] == key + suffix]
                assert len(group) == len({r["task_id"] for r in group}) == n
                ids = [(r["task_id"], r["prompt_hash"]) for r in group]
                if prompts is None:
                    prompts = ids
                assert prompts == ids
                tokens = [r["sha256"] for r in group]
                assert outputs.setdefault(arm, tokens) == tokens
                timed = sum(max(0, int(r["visible"]) - 1) for r in group)
                rates.append(1000 * timed / sum(float(r["stream_ms"]) for r in group))
                combined.extend(group)
            assert math.isclose(mean(rates), stats["mean"])
            for k in ("offered", "accepted", "windows", "tokens"):
                assert sum(int(r[k]) for r in combined) == stats[k]
            if kind == "human":
                assert sum(r["passed"] == "True" for r in combined) == stats["passed"]
            print(kind, key, round(mean(rates), 2), "tokens/s", stats.get("passed", ""))
    panel = rows("mtp-perf-rates.csv")
    for model in ("2.25", "2.75"):
        for drafter in ("H64", "U2"):
            pair = [
                r
                for r in panel
                if (r["model"], r["panel"], r["drafter"]) == (model, "all", drafter)
            ]
            a, b, avg = sorted(pair, key=lambda r: r["replica"])
            assert [r["replica"] for r in (a, b, avg)] == ["1", "2", "mean"]
            assert math.isclose(
                mean([float(a["stream"]), float(b["stream"])]), float(avg["stream"]), abs_tol=1.1e-5
            )
            assert a["accepted"] == b["accepted"] == avg["accepted"]
            assert a["offered"] == b["offered"] == avg["offered"]
            print("draft", model, drafter, avg["stream"], avg["accepted"], "/", avg["offered"])


def verify_banks():
    data = read("batches.json")
    assert data["bytes"] == 25322475969 and len(data["batches"]) == 80
    recovered = 0
    for layer in range(40):
        for first in (0, 128):
            row = data["batches"][f"{layer:02}-{first:03}"]
            assert (row["layer"], row["first"], row["count"]) == (layer, first, 128)
            assert [m["width"] for m in row["results"]] == [2048, 512]
            for m in row["results"]:
                assert 0 <= m["max_residual"] <= 0.003 and set(m["failure"]) <= set(m["fp64"])
                assert all(0 <= v < 1e-6 for v in m["fp64"].values())
                recovered += len(m["fp64"])
    assert recovered == 54
    print("80 half-layer records verified, FP64 recoveries", recovered)
    policies = read("policies.json")
    for layer in ("3", "18", "33"):
        fit = policies[layer]["fit"]
        guard = policies[layer]["guard"]
        cost = np.array(fit["cost"])
        assert assign(cost).tolist() == fit["robust"]
        assert choose(cost, fit["old"], np.array(guard["energy"])).tolist() == guard["tiers"]
        assert np.bincount(guard["tiers"]).tolist() == [128, 96, 32]
    print("Sensitivity quotas and guarded assignments verified")


def check_codec(native):
    rng = np.random.default_rng(9070)
    for n, k in [(1024, 2048), (2048, 512)]:
        raw = np.concatenate(
            (
                rng.integers(0, 256, n * k // 4, dtype=np.uint8),
                (rng.random(n * k // 128, dtype=np.float32) + 0.01).view(np.uint8),
            )
        )
        matrices = repack(raw[None, :], n, k)[0]
        restored = np.concatenate([direct(m, n // len(matrices), k) for m in matrices])
        assert np.array_equal(unpack(raw, n, k), restored)
    if native:
        w = rng.standard_normal((128, 128), dtype=np.float32)
        for size in (0, 160):
            q, labels, scales = encode(w, rng.standard_normal((size, 128), dtype=np.float32))
            assert np.array_equal(q, unpack(labels.tobytes() + scales.tobytes(), 128, 128))
    print("CPU codec checks passed", "(including native projection)" if native else "")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", action="store_true", help="Also test blocks.dll")
    args = cli.parse_args()
    verify_runs()
    verify_banks()
    check_codec(args.native)
