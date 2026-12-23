"""Bind the block-33 path and scale ablations to the same inputs and controls."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

from qwen_widths import (ROOT, RESULTS, EXPERT_BYTES, check_quality, digest, paired,
                         verify, verify_sources)


def read(path):
    return json.loads(path.read_bytes())


def quality(path, timing, ref):
    q = read(path.with_name(path.name + "-quality.json"))
    verify(q.pop("experts") == list(range(256)), f"{path}: expert order")
    verify(q.pop("sha256") == timing["sha256"] and q.pop("bytes") == 256 * EXPERT_BYTES,
           f"{path}: payload mismatch")
    for key in ("trace_sha256", "model", "model_bytes", "reference_sha256", "routes_sha256",
                "bank_sha256", "reference_energy_share"):
        verify(q.pop(key) == ref[key], f"{path}: mismatched {key}")
    for key in ("train_routes", "test_routes", "active_test"):
        verify(q[key] == ref["variants"]["w4"]["quality"][key], f"{path}: mismatched {key}")
    q["mean_window_relative_l2"] = mean(q["window_relative_l2"])
    check_quality(q, ref["reference_energy_share"], str(path))
    return q


def load(root, ref, mode, control=None, prior=False):
    gain = control is not None
    prefix = "refit-" if prior else "fast-" if gain else "vit-"
    build = root / (prefix + mode)
    directory = "qwen33-" + ("fast-" if gain and not prior else "") + mode
    stem = "our-layer" + ("" if mode == "off" else "-" + mode)
    path = root / directory / (stem + ("-gain" if gain else ""))
    t = read(path.with_suffix(".json"))
    verify(t.pop("experts") == list(range(256)) and t["bytes"] == 256 * EXPERT_BYTES,
           f"{path}: wrong expert layout")
    verify(t["search"] == ("beam" if mode == "off" else mode)
           and not t["output_h128"] and t.get("refit", False) is gain, f"{path}: wrong mode")
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    for k, v in (("HIP_ARCH", "gfx1201"), ("TRELLIS_VITERBI", mode),
                 ("TRELLIS_BEAM_WIDTH", "4"), ("TRELLIS_SCALE_TRIALS", "3")):
        verify(f"{k}:STRING={v}" in cache, f"{path}: wrong build setting {k}")
    verify(digest(build / "trellis_tiled.dll") == t["dll_sha256"], f"{path}: wrong DLL")
    if gain:
        verify(t["control_sha256"] == control and 0 < t["changed_scales"] <= t["bytes"] // 18,
               f"{path}: wrong refit source or count")
    if not gain or path.with_suffix(".bin").exists():
        verify(digest(path.with_suffix(".bin")) == t["sha256"], f"{path}: stale binary")
    verify(t["warm_batch"] == 16 and len(t["seconds"]) == 3, f"{path}: bad timing count")
    for total, stages in zip(t["seconds"], t["prep_encode_seconds"], strict=True):
        verify(len(stages) == 2 and all(len(pair) == 2 for pair in stages) and
               all(isfinite(x) and x > 0 for pair in stages for x in pair)
               and isclose(sum(map(sum, stages)), total), f"{path}: invalid timing")
    t["median_seconds"] = median(t["seconds"])
    return dict(timing=t, quality=quality(path, t, ref), compatible_with_existing_reader=mode != "circular")


def summarize(root, trace, model, prior):
    widths = RESULTS / "qwen4-layer33-widths.json"
    device = RESULTS / "qwen4-layer33-device.json"
    ref, sushi = read(widths), read(device)
    verify_sources(ref, trace, model)
    verify(sushi["experts"] == 256 and sushi["sha256"] == ref["stq"]["timing"]["sha256"],
           "PAIR1 payload mismatch")
    baselines = {k: ref["variants"][k] for k in ("w4", "w32")}
    baselines["stq"] = ref["stq"]
    runs = {}
    for mode in ("off", "reset", "circular"):
        if mode == "off":
            base = baselines["w4"]
            verify(digest(root / "qwen33-w4/our-layer.bin") == base["timing"]["sha256"],
                   "Wrong width-4 control")
            name = "w4"
        else:
            base = runs[mode] = load(root, ref, mode)
            name = mode
        control = base["timing"]["sha256"]
        result = runs[name + "_gain"] = load(root, ref, mode, control)
        result["paired_vs_unfitted"] = paired(result["quality"], base["quality"])
        if prior:
            old = load(root, ref, mode, control, prior=True)
            verify(old["timing"]["sha256"] == result["timing"]["sha256"] and
                   old["quality"] == result["quality"], f"{name}: memory optimization changed results")
            result["before_coalescing"] = old["timing"]
    cpu = root / "qwen33-reset/our-layer-reset-refit"
    t = read(cpu.with_suffix(".json"))
    verify(t["source_sha256"] == runs["reset"]["timing"]["sha256"], "Wrong CPU refit source")
    runs["reset_cpu_gain"] = dict(timing=t, quality=quality(cpu, t, ref))
    for run in runs.values():
        run["paired_vs"] = {k: paired(run["quality"], b["quality"]) for k, b in baselines.items()}
    report = {key: ref[key] for key in ("hardware", "model", "layer", "train_tokens", "eval_tokens",
              "trace_sha256", "reference_sha256", "routes_sha256", "bank_sha256",
              "reference_energy_share", "window_sources", "quality_scope")}
    report.update(controls={p.name: digest(p) for p in (widths, device)},
                  stq_device_seconds=sushi["seconds"], variants=runs,
                  timing_scope="Three warm HIP preparation plus encoding sums. Host unpack and moments excluded. CPU gain is incremental only. See VITERBI.md.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "build/trellis-hip")
    parser.add_argument("--trace-dir", type=Path, default=ROOT / "build/q4-trace")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--compare-prior", action="store_true", help="Check archived pre-coalescing runs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root, args.trace_dir, args.model, args.compare_prior)
    args.output.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
