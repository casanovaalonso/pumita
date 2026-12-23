"""Audit paired layer measurements and bootstrap the same texts across layers."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
import numpy as np

from qwen_widths import verify, digest

LAYERS = (3, 18, 33)
SHARED = ("layer", "model", "train", "evaluation", "train_sha256", "evaluation_sha256",
          "manifest_sha256", "router_sha256", "train_routes_sha256", "dev_routes_sha256",
          "dev_prob_sha256", "types", "banks_sha256", "unseen", "unseen_visits",
          "active_eval", "reference_sha256", "energy")
BUILDS = {"reset": "reset", "gain": "reset", "down": "reset", "rank": "rank",
          "refine": "refine", "both": "both", "student_gram": "both", "combined": "both",
          "adaptive": "reset", "adaptive_rank": "device-rank", "adaptive_both": "device-both"}


def validate(q, energy):
    w = np.array(q["windows"])
    e = np.array(energy)
    verify(w.shape == e.shape == (48,) and (w >= 0).all() and (e > 0).all()
           and np.isfinite(w).all() and isclose(e.sum(), 1.), "Invalid window set")
    verify(q["bytes"] == 256*3*2048*512//64*18 and len(bytes.fromhex(q["sha256"])) == 32,
           "Invalid expert payload")
    verify(isclose(float(np.sqrt(e @ (w*w))), q["relative_l2"]) and
           isclose(w.mean(), q["mean_window"]) and -1 <= q["cosine"] <= 1, "Invalid metric")


def match(a, b):
    for k in SHARED:
        verify(a[k] == b[k], "Cannot pair different " + k)


def paired(candidate, baseline):
    # Average the three observations of each text before stratified sampling.
    delta = candidate - baseline
    verify(delta.shape == (3, 48), "Expected all layers and windows")
    text = delta.mean(axis=0).reshape(12, 4)
    rng = np.random.default_rng(20261223)
    rows = rng.integers(0, 12, size=(10000, 12, 4))
    means = text[rows, np.arange(4)].mean(axis=(1, 2))
    return dict(mean_delta=delta.mean().item(), wins=(delta<0).sum(axis=1).tolist(),
                ties=(delta==0).sum(axis=1).tolist(), by_source=text.mean(axis=0).tolist(),
                ci95=np.quantile(means, [.025,.975]).tolist())


def check_decoder(run, expected):
    # Earlier measurements used the original fixed path. Never attribute
    # their scores to an unverified replacement DLL.
    original = "45f552fa0e8c86c7d2f2191369e2cc03dec5b0edd97c5c5fbb2d569a3a8d5c5c"
    verify(run.get("decoder_sha256", original) == expected, "Unexpected scoring decoder")


def summarize(root, reset, runs):
    manifest = root / "fresh/manifest.json"
    domains = ["general", "math", "whole_func_string", "func_documentation_string"]
    rows = json.loads(manifest.read_bytes())
    verify([r["domain"] if r["source"] == "docs" else r["source"] for r in rows] == domains*12,
           "Window order changed")
    hashes = {k: digest(v/"trellis_tiled.dll") for k,v in
              [("reset",reset), ("rank",root/"rank"), ("refine",root/"refine"), ("both",root/"both")]}
    for mode in ("device-reset", "device-rank", "device-both"):
        hashes[mode] = digest(root/mode/"trellis_tiled.dll")
    layers = []
    for layer in LAYERS:
        a, b = [json.loads((runs/f"{name}-{layer}.json").read_bytes()) for name in ("down", "search")]
        c = json.loads((runs/f"device-{layer}.json").read_bytes())
        match(a,b)
        match(a,c)
        verify(c["device_control_sha256"] == b["variants"]["adaptive"]["sha256"]
               and c["dll_sha256"]["device_adaptive"] == hashes["device-reset"],
               "Adaptive preparation changed the payload")
        verify(a["layer"] == layer and a["train"] == 16384 and a["evaluation"] == 12288
               and a["manifest_sha256"] == digest(manifest), "Wrong split")
        verify(digest(root/f"fresh/{layer}.f32") == a["evaluation_sha256"], "Capture mismatch")
        record = {key:a[key] for key in SHARED}
        record.update(accepted_joint=b["accepted_joint"], mixture_ratio=b["mixture_ratio"],
                      variants={}, host_seconds={})
        record.update(device_control_sha256=c["device_control_sha256"],
                      device_control_times=c["hip"]["device_adaptive"])
        for suite, r in (("down",a), ("search",b), ("device",c)):
            check_decoder(r, digest(root/"study_decode.dll"))
            record["host_seconds"][suite] = r["unpack_moments"]
            for name, q in r["variants"].items():
                verify(name not in record["variants"], "Repeated method")
                validate(q, a["energy"])
                if name in BUILDS:
                    verify(r["dll_sha256"][name] == hashes[BUILDS[name]], "DLL mismatch")
                    times = r["hip"][name]
                    verify(len(times)==2 and all(isfinite(t) and t>0 for t in times), "Bad timing")
                    q["prepare_encode_seconds"] = times
                if name in r["cpu_target"]:
                    q["extra_cpu_seconds"] = r["cpu_target"][name]
                record["variants"][name] = q
        verify(set(record["variants"]) == set(BUILDS) | {"joint", "mixture"}, "Missing ablation")
        verify(0 <= b["accepted_joint"] <= 256 and 0 <= b["mixture_ratio"] <= 1, "Bad fit")
        layers.append(record)
    matrix = {key:np.array([r["variants"][key]["windows"] for r in layers])
              for key in layers[0]["variants"]}
    summary = {k:dict(mean_window=v.mean().item(), vs_reset=paired(v,matrix["reset"]))
               for k,v in matrix.items()}
    for k, control in [("adaptive_rank","adaptive"), ("adaptive_both","adaptive_rank"),
                       ("adaptive_both","both"), ("adaptive_rank","rank"),
                       ("both","refine"), ("both","rank"), ("student_gram","both"),
                       ("combined","both"), ("combined","student_gram"), ("joint","combined"),
                       ("mixture","joint")]:
        summary[k]["vs_"+control] = paired(matrix[k],matrix[control])
    return dict(scope="Qwen4-35B-A3B Q4_K_M routed experts only, 2.25 bpw. Development split.",
                layers=layers, domains=domains, windows=rows, dll_sha256=hashes, summary=summary,
                decoder_sha256=digest(root/"study_decode.dll"),
                token_audit_sha256=digest(root/"fresh"/"ids.bin"),
                timing="Seconds per layer, first calls included. Gate/up shared within a batch charged to each arm. Additional CPU times are incremental. See THREE_LAYERS.md.",
                interval="Paired mean L2 delta, stratified text bootstrap across all three layers, 10000 draws, seed 20261223.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("build/trellis-hip/qwen-three"))
    p.add_argument("--reset", type=Path, default=Path("build/trellis-hip/fast-reset"))
    p.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    opt = p.parse_args()
    report = summarize(opt.root, opt.reset, opt.runs or opt.root/"runs")
    with opt.out.open("xb") as file:
        file.write((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
