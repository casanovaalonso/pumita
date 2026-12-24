"""Rank routed H64 experts by estimated BF16 output loss on fit only (CPU).

Per expert we approximate sum_t p_te² ||FFN_H64(x_t) - FFN_BF16(x_t)||².
The layer proxy adds expert scores, omitting cross terms. It is neither a
measurement of Q4_K improvement nor a downstream sensitivity estimate.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from qwen_bf16_encode import (FIT_SHA256, ROOT, SIZE, TABLE_SHA256, TOKENS, TOP_K,
                              atomic_write, bf16, digest, read_capture, require_fields)
from qwen_bf16_run import check_chain
from qwen_bf16_shards import (EXPERTS, LAYERS, MID, REVISION, WIDTH, _unique,
                              layer_weights, load_inventory)


def squared_routes(x, router, ids):
    """Keep the original teacher choices, including ties. Recompute logits in FP32."""
    z = np.take_along_axis(x @ router.T, ids, axis=1).astype(np.float64)
    weights = np.exp(z - z.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)) ** 2


def sample(weights, limit):
    """Midpoints of equal p² mass intervals in token order, or exact for rare experts."""
    if len(weights) <= limit:
        return np.arange(len(weights)), weights
    cdf = np.cumsum(weights, dtype=np.float64)
    step = cdf[-1] / limit
    return np.searchsorted(cdf, (np.arange(limit) + .5) * step), np.full(limit, step)


def distortion(ref, quant, weights):
    ref = ref.astype(np.float64)
    error = ref - quant
    return (float(weights @ np.sum(error**2, axis=1)),
            float(weights @ np.sum(ref**2, axis=1)))


def rank(rows):
    experts = sorted(rows, key=lambda r: (-r["score"], r["layer"], r["expert"]))
    layers = []
    for layer in sorted({r["layer"] for r in rows}):
        group = [r for r in rows if r["layer"] == layer]
        totals = {k: sum(r[k] for r in group) for k in ("score", "energy", "sum_p2", "count")}
        layers.append(dict(layer=layer, **totals,
                           relative_l2=(totals["score"] / totals["energy"])**.5))
    return sorted(layers, key=lambda r: -r["score"]), experts


def check_receipt(bank, meta, counts, router_sha, bank_sha):
    require_fields(bank, dict(meta, calibration_counts=counts, unseen=np.flatnonzero(
        np.asarray(counts) == 0).tolist(), source="BF16", captures="BF16",
        router_sha256=router_sha, bank_sha256=bank_sha,
        format="trellis-h64-circular-v1", table_sha256=TABLE_SHA256))


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def score_layer(args, inv, manifest, layer):
    from qwen_three import decode, hidden

    stem = f"layer-{layer:02}"
    gu, down, gate = layer_weights(args.root, inv, layer)
    x, ids, meta = read_capture(args.work/"capture", inv, layer)
    counts = np.bincount(ids.ravel(), minlength=EXPERTS)
    require_fields(read_json(args.work/"capture"/(stem+".json")), dict(counts=counts.tolist()))
    receipt = read_json(args.work/"banks"/(stem+".json"))
    router_sha = sha256(gate).hexdigest()
    bank_sha = manifest["layers"][str(layer)]
    check_receipt(receipt, meta, counts.tolist(), router_sha, bank_sha)
    path = args.work/"banks"/(stem+".bin")
    if path.stat().st_size != EXPERTS*3*SIZE or digest(path) != bank_sha:
        raise ValueError(f"Corrupt bank {layer}")
    bank = np.memmap(path, mode="r", dtype="u1", shape=(EXPERTS, 3, SIZE))
    router = bf16(gate)
    p2 = np.empty(ids.shape, dtype=np.float64)
    for i in range(0, TOKENS, 2048):
        batch = slice(i, i + 2048)
        p2[batch] = squared_routes(bf16(x[batch]), router, ids[batch])
    groups = np.split(np.argsort(ids, axis=None, kind="stable"), counts.cumsum()[:-1])
    rows = []
    for e, slots in enumerate(groups):
        weights = p2.ravel()[slots]
        selected, mass = sample(weights, args.samples)
        score = energy = 0.
        if len(selected):
            a = bf16(x[slots[selected] // TOP_K])
            # Frozen teacher order: gate then up, with down stored as [width, mid].
            w = bf16(gu[e])
            ref = hidden(a, w[:MID], w[MID:]) @ bf16(down[e]).T
            wq = decode(bank[e, :2], WIDTH, circular=True)
            quant = hidden(a, wq[:MID], wq[MID:]) @ decode(bank[e, 2], MID, circular=True).T
            score, energy = distortion(ref, quant, mass)
        rows.append(dict(layer=layer, expert=e, count=len(slots), samples=len(selected),
                         sum_p2=float(weights.sum()), score=score, energy=energy))
    return rows, dict(meta, bank_sha256=bank_sha, router_sha256=router_sha)


def build(args):
    from qwen_three import TABLE, decoder_path

    if args.samples < 1:
        raise ValueError("Expected positive sample count")
    if digest(args.work/"corpus"/"fit.i32") != FIT_SHA256:
        raise ValueError("Calibration hash mismatch")
    inv = load_inventory(args.root, args.work/"inventory.json")
    if check_chain(args.work/"capture", inv, 16, FIT_SHA256) != LAYERS:
        raise ValueError("Incomplete fit capture chain")
    config = read_json(args.root/"config.json")["text_config"]
    if config["hidden_act"] != "silu" or config.get("norm_topk_prob", True) is not True:
        raise ValueError("Expected SwiGLU and normalized routing")
    manifest_path = args.work/"banks"/"manifest.json"
    manifest = read_json(manifest_path)
    require_fields(manifest, dict(format="trellis-h64-circular-v1", table_sha256=TABLE_SHA256))
    if sha256(TABLE).hexdigest() != TABLE_SHA256:
        raise ValueError("Wrong circular decoder table")
    provenance = dict(decoder_sha256=digest(decoder_path()), index_sha256=inv["index_sha256"],
                      router_sha256=inv["router_sha256"], config_sha256=inv["config_sha256"],
                      bank_manifest_sha256=digest(manifest_path), table_sha256=TABLE_SHA256,
                      numpy=np.__version__, script_sha256=digest(Path(__file__)), captures=[])
    rows = []
    for layer in range(LAYERS):
        group, meta = score_layer(args, inv, manifest, layer)
        rows.extend(group)
        provenance["captures"].append(meta)
        print(f"Layer {layer:02} score {sum(r['score'] for r in group):.8g}", flush=True)
    layers, experts = rank(rows)
    return dict(schema="qwen4-importance-v1", fit_sha256=FIT_SHA256, revision=REVISION,
                tokens=TOKENS, top_k=TOP_K, split="fit", samples_per_expert=args.samples,
                proxy="sum p^2 * squared L2(H64 - BF16) per routed expert; additive layer score",
                routing="FP32 logits on captured BF16 inputs, FP64 softmax over teacher IDs",
                sampling="midpoints of equal p^2 mass in token order; exact if count <= limit; zero if unseen",
                relative_l2="sqrt(sum score / sum p^2-weighted BF16 energy), no cross terms",
                provenance=provenance, layers=layers, experts=experts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT/"build/Qwen4-35B-A3B-BF16")
    parser.add_argument("--work", type=Path, default=ROOT/"build/qwen4-bf16-full")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--out", type=Path, default=ROOT/"build/qwen4-importance/ranking.json")
    args = parser.parse_args()
    os.environ.setdefault("QWEN_DECODE", str(ROOT/"build/trellis-hip/qwen-quality/refined/study_decode.dll"))
    result = build(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out, json.dumps(result, indent=2, allow_nan=False).encode())
