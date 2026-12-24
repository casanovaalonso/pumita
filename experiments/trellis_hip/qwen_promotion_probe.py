"""Local CPU diagnostic on calibration data. Never used to choose the layers."""
import json
from hashlib import sha256
import os

import numpy as np

from qwen_bf16_encode import EXPERTS, MID, ROOT, SIZE, WIDTH, bf16, digest, read_capture
from qwen_bf16_shards import layer_weights, load_inventory
from qwen_importance import distortion, read_json, sample, squared_routes
from qwen_mixed import BANK_MANIFEST, BF16, LAB, WORK, allocate
from qwen_q4k import Q4K


def choose(rows):
    observed = [r for r in rows if r["count"]]
    highest = min(observed, key=lambda r: (-r["score"], r["expert"]))
    other = min((r for r in observed if r != highest), key=lambda r: (-r["count"], r["expert"]))
    return [highest["expert"], other["expert"]]


def measure(x, mass, teacher, h64, q4):
    def forward(w):
        gate, up, down = w
        z = x @ gate.T
        return (z / (1 + np.exp(-np.clip(z, -80, 80))) * (x @ up.T)) @ down.T
    ref = forward(teacher)
    error_h, energy = distortion(ref, forward(h64), mass)
    error_q, _ = distortion(ref, forward(q4), mass)
    if not (energy > 0 and error_h > 0):
        raise ValueError("Degenerate calibration sample")
    return dict(h64_relative_l2=(error_h/energy)**.5, q4k_relative_l2=(error_q/energy)**.5,
                squared_error_reduction=1-error_q/error_h, energy=energy,
                h64_squared_error=error_h, q4k_squared_error=error_q)


def probe():
    from qwen_three import decode
    ranking = LAB/"ranking.json"
    data = read_json(ranking)
    plan = allocate(data, 12232654848)
    if digest(WORK/"banks/manifest.json") != BANK_MANIFEST:
        raise ValueError("H64 bank identity changed")
    hashes = read_json(WORK/"banks/manifest.json")["layers"]
    inv = load_inventory(BF16, WORK/"inventory.json")
    dll = ROOT/"build/amd-fork/bin/ggml-base.dll"
    q = Q4K(dll)
    result = []
    for layer in plan["promoted"]:
        gu, down, gate = layer_weights(BF16, inv, layer)
        x, ids, _ = read_capture(WORK/"capture", inv, layer)
        path = WORK/"banks"/f"layer-{layer:02}.bin"
        if digest(path) != hashes[str(layer)]:
            raise ValueError("H64 layer hash mismatch")
        bank = np.memmap(path, mode="r", dtype="u1", shape=(EXPERTS, 3, SIZE))
        rows = [r for r in data["experts"] if r["layer"] == layer]
        for e in choose(rows):
            tokens, slots = np.nonzero(ids == e)
            weights = []
            for start in range(0, len(tokens), 2048):
                idx = tokens[start:start+2048]
                mass = squared_routes(bf16(x[idx]), bf16(gate), ids[idx])
                weights.append(mass[np.arange(len(idx)), slots[start:start+2048]])
            sel, mass = sample(np.concatenate(weights), data["samples_per_expert"])
            teacher = (bf16(gu[e, :MID]), bf16(gu[e, MID:]), bf16(down[e]))
            h64 = tuple(decode(block, width, circular=True)
                        for block, width in zip(bank[e], (WIDTH, WIDTH, MID)))
            blob = q.encode_expert(gu[e], down[e])
            metrics = measure(bf16(x[tokens[sel]]), mass, teacher, h64, q.dequantize(blob))
            expected = next(r["score"] for r in rows if r["expert"] == e)
            if not np.isclose(metrics["h64_squared_error"], expected, rtol=.001, atol=1e-8):
                raise ValueError(f"Unable to reproduce ranking for {layer}/{e}")
            result.append(dict(layer=layer, expert=e, samples=len(sel), **metrics,
                               q4k_sha256=sha256(blob).hexdigest()))
            print(layer, e, metrics["squared_error_reduction"], flush=True)
    return dict(ranking_sha256=digest(ranking), ggml_sha256=digest(dll), split="fit", rows=result)


if __name__ == "__main__":
    os.environ.setdefault("QWEN_DECODE", str(ROOT/"build/trellis-hip/qwen-quality/refined/study_decode.dll"))
    values = probe()
    with (LAB/"probe.json").open("x", encoding="utf-8") as out:
        json.dump(values, out, indent=2, allow_nan=False)
