"""Compare HIP + Vulkan with fully resident HIP on isolated SmolLM2 matrices.

Use one process, one GPU, and two independent workspaces per backend.
Only aggregate warm wall times. Setup is sequential and shares HIP startup.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter as clock

import numpy as np
from hip_gram import HipGram
from quant_amd import gguf_encoder as cpu
from qwen3_trellis import init_device, levels
from smol_ldlq_bench import load_weights


GPU = "AMD Radeon RX 9070 XT"
REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
MODEL = Path("data/agent_lab/hf/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots") / REV / "model.safetensors"


def digest(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def parity(got, expected):
    if got.dtype != np.uint8 or got.shape != expected.shape:
        raise ValueError(f"Malformed packed matrix: {got.dtype}, {got.shape}")
    diff = (got != expected).reshape(-1, 18)
    return dict(blocks=len(diff), changed_blocks=int(diff.any(axis=1).sum()),
                changed_scales=int(diff[:, :2].any(axis=1).sum()),
                changed_codes=int(diff[:, 2:].any(axis=1).sum()), sha256=digest(got))


def run(gram_dll, vk_dll, hip_dll, rounds, tiled_dll=None):
    from hip_encoder import HipEncoder

    if rounds < 2 or rounds % 2:
        raise ValueError("Use a positive even round count")
    matrices = {k: load_weights(MODEL, k) for k in ("gate", "up", "down")}
    rng = np.random.default_rng(42)
    grams = {}
    for n in (576, 1536):
        x = rng.standard_normal((1024, n))
        grams[n] = x.T @ x / len(x)
    table = levels()
    report = dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                  gpu_selector=GPU, revision=REV, seed=42, synthetic_rows=1024, rounds_ms=[],
                  env={k: os.getenv(k) for k in ("HIP_VISIBLE_DEVICES", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")})
    binaries = [gram_dll, vk_dll, hip_dll, Path(__file__), Path(cpu.__file__),
                Path(__file__).with_name("hip_encoder.py")]
    binaries.extend(vk_dll.parent / (s + ".spv") for s in ("trellis_encode", "ldlq_step"))
    if tiled_dll:
        binaries.append(tiled_dll)
    report["sha256"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in binaries}
    report["inputs"] = {k: digest(v) for k, v in matrices.items()}
    report["inputs"].update({str(n): digest(g) for n, g in grams.items()})
    report["inputs"]["table"] = digest(table)
    with ExitStack() as stack:
        device = init_device(GPU, dll=str(vk_dll.resolve()))
        stack.callback(device.close)
        factors = {n: cpu.prepare_gram(g) for n, g in grams.items()}
        expected = {k: cpu.encode(device, w, table, factors[w.shape[1]]) for k, w in matrices.items()}
        report["packed_sha256"] = {k: digest(v) for k, v in expected.items()}
        start = clock()
        hybrid = {n: stack.enter_context(HipGram(gram_dll, n)) for n in grams}
        mid = clock()
        hip = {n: stack.enter_context(HipEncoder(hip_dll, n,
               sum(len(w) for w in matrices.values() if w.shape[1] == n), table)) for n in grams}
        report["sequential_setup_ms"] = {"hybrid_first": (mid-start)*1000,
                                        "hip_second": (clock()-mid)*1000}
        arms = {"hybrid": hybrid, "hip": hip, "hybrid_batch": hybrid, "hip_batch": hip}
        if tiled_dll:
            tiled = {n: stack.enter_context(HipEncoder(tiled_dll, n,
                     sum(len(w) for w in matrices.values() if w.shape[1] == n), table)) for n in grams}
            arms.update(tiled=tiled, tiled_batch=tiled)
        report["factor_checks"] = {m: {str(n): {} for n in grams} for m in arms}
        # Track each distinct output, including transient or warmup mismatches.
        variants = {m: {k: {} for k in matrices} for m in arms}

        def trial(arm, iteration):
            sessions = arms[arm]
            start = clock()
            f = {n: sessions[n].prepare_gram(g) for n, g in grams.items()}
            ready = clock()
            out, times = {}, {}
            last = ready
            # Include concatenation cost. Never concatenate experts with
            # different input statistics even if they have the same shape.
            batch = arm.endswith("_batch")
            inputs = ({"gate_up": np.concatenate((matrices["gate"], matrices["up"])),
                       "down": matrices["down"]} if batch else matrices)
            for name, weights in inputs.items():
                width = weights.shape[1]
                if not arm.startswith("hybrid"):
                    out[name] = sessions[width].encode(weights)
                else:
                    out[name] = cpu.encode_resident(device, weights, table, f[width])
                now = clock()
                times[name] = (now-last)*1000
                last = now
            times.update(prepare=(ready-start)*1000, encode=(last-ready)*1000, total=(last-start)*1000)
            # Outside timing, fingerprint all three FP32 fields in the
            # hybrid case and the underlying FP64 triangle on resident HIP.
            for n, s in sessions.items():
                if arm.startswith("hybrid"):
                    fingerprint = ":".join(digest(x) for x in vars(f[n]).values())
                else:
                    fingerprint = digest(s.read_lower())
                report["factor_checks"][arm][str(n)].setdefault(fingerprint, []).append(iteration)
            if batch:
                out["gate"], out["up"] = np.split(out.pop("gate_up"), 2)
            for name, values in out.items():
                diff = parity(values, expected[name])
                entry = variants[arm][name].setdefault(diff["sha256"], dict(diff, iterations=[]))
                entry["iterations"].append(iteration)
            return times

        report["warmup_ms"] = {m: trial(m, 0) for m in arms}
        for i in range(rounds):
            order = list(arms)
            shift = i % len(order)
            order = order[shift:] + order[:shift]
            report["rounds_ms"].append({m: trial(m, i+1) for m in order})
        report["median_ms"] = {
            m: {k: median(r[m][k] for r in report["rounds_ms"]) for k in report["warmup_ms"][m]}
            for m in arms}
        report["parity"] = {m: {k: list(v.values()) for k, v in arm.items()} for m, arm in variants.items()}
        report["bit_exact"] = all(not v["changed_blocks"] for arm in report["parity"].values()
                                  for outputs in arm.values() for v in outputs)
        report["stable_factors"] = all(len(checks) == 1 for arm in report["factor_checks"].values()
                                       for checks in arm.values())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gram_dll", "vk_dll", "hip_dll"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--tiled-dll", type=Path)
    report = run(**vars(parser.parse_args()))
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["bit_exact"] or not report["stable_factors"]:
        raise SystemExit(1)
