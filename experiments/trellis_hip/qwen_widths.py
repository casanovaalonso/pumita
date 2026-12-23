"""Verify the Qwen4 block-33 beam sweep against the original paired report, CPU only."""
import argparse
from hashlib import file_digest, sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/trellis-amd"
CONFIGS = {  # surviving paths, RMS scale seeds, signed output rotation
    "w4": (4, 3, False), "w8": (8, 3, False), "w16": (16, 3, False),
    "w32": (32, 3, False), "w16g9": (16, 9, False), "w16h": (16, 3, True),
}
PROJECTIONS = ("gate", "up", "down")
EXPERT_BYTES = 3 * 2048 * 512 // 64 * 18


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_sources(ref, trace, model):
    sys.path.insert(0, str(ROOT.parent / "llama.cpp/gguf-py"))
    import gguf

    verify((ref["layer"], ref["train_tokens"], ref["eval_tokens"]) == (33, 16384, 6144),
           "Wrong reference layer or split")
    verify(digest(trace / "33.f32") == ref["trace_sha256"], "Wrong input capture")
    manifest = trace / "manifest.json"
    verify(digest(manifest) == ref["source_manifest_sha256"], "Wrong source manifest")
    rows = json.loads(manifest.read_bytes())
    verify(len(rows) == 88 and all(digest(trace / f"{i}.txt") == r["sha256"]
                                   for i, r in enumerate(rows)), "Capture text mismatch")
    verify(model.name == ref["model"] and model.stat().st_size == ref["model_bytes"], "Wrong GGUF")
    tensors = {t.name: t for t in gguf.GGUFReader(model).tensors}
    for name, expected in zip(PROJECTIONS, ref["bank_sha256"], strict=True):
        t = tensors[f"blk.33.ffn_{name}_exps.weight"]
        verify(t.tensor_type == gguf.GGMLQuantizationType.Q4_K and sha256(t.data).hexdigest() == expected,
               f"Wrong source bank: {name}")


def check_quality(q, shares, label):
    windows = q["window_relative_l2"]
    verify(len(windows) == 24 and len(q["weights_relative_l2"]) == 3 and
           all(isfinite(x) and x >= 0 for x in windows + q["weights_relative_l2"]),
           f"{label}: bad window or weight errors")
    routed = q["routed"]
    expected = sum(w * e * e for e, w in zip(windows, shares, strict=True))
    verify(-1 <= routed["cosine"] <= 1 and isclose(expected ** 0.5, routed["relative_l2"]) and
           isclose(mean(windows), q["mean_window_relative_l2"]), f"{label}: inconsistent metrics")


def load_run(root, ref, name):
    width, seeds, h128 = CONFIGS[name]
    directory = root / f"qwen33-{name}"
    stem = "our-layer-h128" if h128 else "our-layer"
    timing = json.loads((directory / f"{stem}.json").read_bytes())
    q = json.loads((directory / f"{stem}-quality.json").read_bytes())
    payload = directory / f"{stem}.bin"
    verify(timing.pop("experts") == q.pop("experts") == list(range(256)), f"{name}: expert order")
    verify(timing.pop("output_h128", False) is h128, f"{name}: wrong output transform")
    verify(payload.stat().st_size == q.pop("bytes") == timing["bytes"] == 256 * EXPERT_BYTES and
           digest(payload) == q.pop("sha256") == timing["sha256"], f"{name}: payload mismatch")
    build = root / ("verified-default" if name == "w4" else f"qwen-{name}")
    verify(digest(build / "trellis_tiled.dll") == timing["dll_sha256"], f"{name}: DLL mismatch")
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    options = dict(line.split("=", 1) for line in cache if line.startswith(("TRELLIS_", "HIP_ARCH:")))
    # Builds predating these switches used four paths and three scale seeds.
    verify(options["HIP_ARCH:STRING"] == "gfx1201" and
           options.get("TRELLIS_BEAM_WIDTH:STRING", "4") == str(width) and
           options.get("TRELLIS_SCALE_TRIALS:STRING", "3") == str(seeds), f"{name}: build configuration")
    seconds, parts = timing["seconds"], timing["prep_encode_seconds"]
    verify(timing["warm_batch"] == 16 and len(seconds) == len(parts) == 3, f"{name}: timing count")
    for total, stages in zip(seconds, parts, strict=True):
        verify(len(stages) == 2 and all(len(pair) == 2 for pair in stages) and
               all(isfinite(s) and s > 0 for pair in stages for s in pair) and
               isclose(total, sum(map(sum, stages))), f"{name}: inconsistent stage times")
    timing.update(median_seconds=median(seconds), bpw=8 * timing["bytes"] / (256 * 3 * 2048 * 512))
    for key in ("trace_sha256", "model", "model_bytes", "reference_sha256", "routes_sha256",
                "bank_sha256", "reference_energy_share"):
        verify(q.pop(key) == ref[key], f"{name}: mismatched {key}")
    for key in ("train_routes", "test_routes", "active_test"):
        verify(q[key] == ref["our"]["quality"][key], f"{name}: mismatched {key}")
    q["mean_window_relative_l2"] = mean(q["window_relative_l2"])
    check_quality(q, ref["reference_energy_share"], name)
    if name == "w4":
        original = ref["our"]["timing"]
        # A rebuild can change the DLL hash. Verify the local DLL above and
        # require the archived payload, timings layout and metrics here.
        verify(q == ref["our"]["quality"] and all(timing[k] == original[k] for k in
               ("sha256", "bytes", "bpw", "warm_batch")), "Original width-4 mismatch")
        with payload.open("rb") as stream:
            stream.seek(ref["control_expert"] * EXPERT_BYTES)
            sample = stream.read(EXPERT_BYTES)
        verify(sample == (root / "qwen33/our-one.bin").read_bytes() and
               sha256(sample).hexdigest() == original["one_sha256"], "Individual expert mismatch")
    return dict(beam_width=width, rms_scale_seeds=seeds, output_h128=h128,
                compatible_with_existing_trellis2_reader=not h128,
                build=build.name, timing=timing, quality=q)


def paired(candidate, baseline):
    delta = [a - b for a, b in zip(candidate["window_relative_l2"], baseline["window_relative_l2"],
                                    strict=True)]
    return dict(lower_error_windows=sum(d < 0 for d in delta), tied_windows=delta.count(0),
                higher_error_windows=sum(d > 0 for d in delta), mean_window_l2_delta=mean(delta),
                global_l2_delta=candidate["routed"]["relative_l2"] - baseline["routed"]["relative_l2"])


def summarize(root, reference, trace_dir, model):
    raw = reference.read_bytes()
    ref = json.loads(raw)
    verify_sources(ref, trace_dir, model)
    shares = ref["reference_energy_share"]
    verify(len(shares) == len(ref["window_sources"]) == 24 and all(w > 0 for w in shares)
           and isclose(sum(shares), 1), "Bad window shares")
    for key in ("our", "stq"):
        check_quality(ref[key]["quality"], shares, key)
    runs = {name: load_run(root, ref, name) for name in CONFIGS}
    for name, run in runs.items():
        baselines = {"w4": runs["w4"], "w16": runs["w16"], "stq": ref["stq"]}
        run["paired_vs"] = {key: paired(run["quality"], other["quality"])
                            for key, other in baselines.items() if key != name}
    report = {k: ref[k] for k in ("hardware", "layer", "train_tokens", "eval_tokens", "model",
              "model_bytes", "trace_sha256", "source_manifest_sha256", "bank_sha256", "routes_sha256",
              "reference_sha256", "reference_energy_share", "window_sources", "control_expert")}
    report.update(reference_report=reference.name, reference_report_sha256=sha256(raw).hexdigest(),
                  original_w4=ref["our"]["timing"], stq=ref["stq"], projection_order=PROJECTIONS,
                  timing_scope="Three warm sums of prepare and encode calls per variant. CPU input preparation is excluded. STQ is one prior warm run.",
                  quality_scope="Routed mixture relative to dequantized Q4_K_M on 24 development windows with fixed routes. Deltas are candidate minus baseline.",
                  variants=runs)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "build/trellis-hip")
    parser.add_argument("--reference", type=Path, default=RESULTS / "qwen4-layer33-sushi.json")
    parser.add_argument("--trace-dir", type=Path, default=ROOT / "build/q4-trace")
    parser.add_argument("--model", type=Path, default=Path.home() / ".lmstudio/models/lmstudio-community"
                        / "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf")
    parser.add_argument("--output", type=Path, default=RESULTS / "qwen4-layer33-widths.json")
    args = parser.parse_args()
    result = summarize(args.root, args.reference, args.trace_dir, args.model)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
