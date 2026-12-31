"""Run python replay_report.py with Python 3.11+ to check the prefill experiments.

Checks the recorded output digests and timings, without regenerating or grading
answers. The release checks and bootstrap intervals are separate from this CSV.
"""
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
LEGS = ("A1", "B1", "B2", "A2")
FULL = list(range(164))
PANELS = {"dflash2": FULL, "mtp": FULL,
          "plain": [23, 15, 74, 24, 157, 152, 14, 86, 153, 59, 149, 129]}


def require(ok, label):
    if not ok:
        raise ValueError(f"Mismatch: {label}")


def metrics(rows):
    def times(key):
        values = [float(row[key + "_ms"]) for row in rows]
        require(all(math.isfinite(x) and x > 0 for x in values), key)
        return values

    ttft, last, done, stream = map(times, ("ttft", "last_visible", "done", "stream"))
    for t, l, d, s in zip(ttft, last, done, stream):
        require(t <= l <= d and abs(d - t - s) < 0.0002, "client clock")
    visible = sum(int(row["visible_tokens"]) for row in rows)
    stops = sum(row["stop_reason"] == "stop" for row in rows)
    tokens = visible + stops
    decode = sum(times("decode"))

    def p95(values):
        return quantiles(values, n=100, method="inclusive")[94]

    # First visible token excluded. The stream clock ends at DONE, including EOS.
    return dict(n=len(rows), visible=visible, stops=stops, tokens=tokens,
                pp=sum(times("prefill")), decode=decode, end=sum(done), last=sum(last),
                ttft=median(ttft), p95=p95(ttft), end50=median(done), end95=p95(done),
                last95=p95(last), native=1000 * tokens / decode,
                stream=1000 * (visible - len(rows)) / sum(stream))


def check(actual, recorded, label):
    for key, value in actual.items():
        expected = recorded[key]
        pairs = zip(value, expected, strict=True) if isinstance(value, list) else [(value, expected)]
        require(all(math.isclose(v, e, rel_tol=1e-10, abs_tol=1e-7) for v, e in pairs),
                f"{label} {key}: {value} vs {expected}")


def replay(name, panels):
    print(name)
    experiment = json.loads((HERE / (name + ".json")).read_bytes())["experiment"]
    raw = (HERE / (name + ".csv")).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == experiment["csv_sha256"], "CSV SHA-256")
    require(experiment["modes"].keys() == panels.keys(), "modes")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    outputs, engines = {}, {}
    for mode, ids in panels.items():
        report = experiment["modes"][mode]
        require(report["panel"] == ("full" if ids == FULL else "small"), mode)
        require(report["mismatches"] == 0, mode)
        runs = []
        for leg, process in zip(LEGS, report["processes"], strict=True):
            label = f"{mode} {leg}"
            arm, engine = process["arm"], process["engine_sha256"]
            require(arm == leg[0] and engines.setdefault(arm, engine) == engine, label)
            rows = []
            for task in ids:
                row = next(reader, None)
                require(row and (row["mode"], row["leg"], int(row["human_eval_id"])) ==
                        (mode, leg, task), f"{label} task {task}")
                digest, reason = row["ids_sha256"], row["stop_reason"]
                visible = int(row["visible_tokens"])
                require(re.fullmatch("[0-9a-f]{64}", digest) and reason in ("stop", "length")
                        and 0 < visible <= 512, f"{label} output {task}")
                signature = (int(row["input_tokens"]), digest, visible, reason)
                require(outputs.setdefault(task, signature) == signature, f"{label} parity {task}")
                rows.append(row)
            runs.append(metrics(rows))
            check(runs[-1], process["metrics"], label)
        print(f"{mode} ({len(ids)} tasks)    A -> B    ms except stream in tokens/s")
        keys = runs[0].keys() - {"n", "tokens", "visible", "stops"}
        require(report["contrast"].keys() == keys, f"{mode} contrast fields")
        for key, recorded in report["contrast"].items():
            legs = [run[key] for run in runs]
            a, b, c, d = legs
            # Average process statistics within each arm, without pooling tasks.
            x, y = (a + d) / 2, (b + c) / 2
            pct = 100 * (y / x - 1)
            check(dict(A=x, B=y, diff=y-x, pct=pct, pairs=[b-a, c-d], legs=legs),
                  recorded, f"{mode} {key}")
            if key in ("pp", "ttft", "p95", "end", "stream"):
                print(f"  {key:7} {x:10.2f} -> {y:10.2f}  {pct:+.2f}%")
    require(next(reader, None) is None and engines["A"] != engines["B"], "ABBA coverage")
    print("OK: matching output hashes, stop reasons and timing summaries.")


def main():
    replay("prefill", PANELS)
    replay("prefill-d275", {mode: FULL for mode in PANELS})
    replay("prefill-d275-mapped", {mode: FULL for mode in PANELS})


if __name__ == "__main__":
    main()
