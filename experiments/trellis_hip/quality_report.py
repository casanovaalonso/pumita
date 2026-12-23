"""Validate and summarize the six experimental arms and the archived PAIR1 control."""
import argparse
import json
from math import isfinite
from pathlib import Path
import numpy as np

from three_report import SHARED, paired, match, validate
from qwen_widths import verify, digest

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "results/trellis-amd/qwen4-three-layers.json"
SUSHI_SHA = "fc3edcee85d201fa00b5ae61f8843cedfd58ca2243314b735cfe9137bc8e358f"
SUITES = {"basis": ("input", "output", "dual", "balance"),
          "circular": ("circular",), "refined": ("refined",)}


def check_run(data, ref, modes):
    match(data, ref)
    verify(set(data["variants"]) == set(data["hip"]) == set(data["cpu_transform"]) == set(modes),
           "Inconsistent arm or timing keys")
    for mode in modes:
        validate(data["variants"][mode], ref["energy"])
        t = data["hip"][mode]
        host = data["cpu_transform"][mode]
        verify(len(t) == 2 and all(isfinite(x) and x>0 for x in t)
               and isfinite(host) and host>=0, "Invalid timing")


def check_sushi(data, ref):
    for k in SHARED:
        if k != "energy":
            verify(data[k] == ref[k], "Unpaired PAIR1 input " + k)
    verify(data["sha256"] == SUSHI_SHA and data["layer"] == 33, "Unexpected PAIR1 pack")
    side_bytes = 256*3*2*(2048+512)
    # Validate the tile stream with the same metric checks as Trellis.
    validate(dict(data, bytes=data["bytes"]-side_bytes), ref["energy"])


def report(args):
    control = json.loads(REFERENCE.read_bytes())
    layer_rows = []
    for ref in control["layers"]:
        layer = ref["layer"]
        for suite, modes in SUITES.items():
            run = json.loads((args.runs/f"{suite}-{layer}.json").read_bytes())
            check_run(run, ref, modes)
            for key, file in (("dll_sha256","trellis_tiled.dll"), ("decoder_sha256","study_decode.dll")):
                path = getattr(args, suite)/file
                if suite == "basis" and key == "decoder_sha256":
                    path = args.basis_decoder
                verify(run[key] == digest(path), "Unexpected binary " + str(path))
            layer_rows.append(run)
    by_name = {}
    for row in layer_rows:
        for name, arm in row["variants"].items():
            by_name.setdefault(name, []).append(arm["windows"])
    summary = {}
    for name, values in by_name.items():
        v = np.array(values)
        timings = [sum(r["hip"][name]) + r["cpu_transform"][name]
                   for r in layer_rows if name in r["hip"]]
        summary[name] = dict(mean_window=float(v.mean()), seconds=float(np.median(timings)))
        for key in ("adaptive_rank", "adaptive_both"):
            baseline = np.array([r["variants"][key]["windows"] for r in control["layers"]])
            summary[name]["vs_"+key] = paired(v, baseline)
        if name == "refined":
            summary[name]["vs_circular"] = paired(v, np.array(by_name["circular"]))
    sushi = json.loads(args.sushi.read_bytes())
    check_sushi(sushi, control["layers"][2])
    return dict(control_sha256=digest(REFERENCE), summary=summary, runs=layer_rows,
                sushi_layer33=sushi, scope="Development data, fixed routes, local relative L2 only")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("runs","basis","basis-decoder","circular","refined","sushi","out"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    result = report(args)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
