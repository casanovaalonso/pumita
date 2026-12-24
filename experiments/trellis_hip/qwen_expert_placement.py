"""Fit-only slot ordering for a fully resident Qwen4 H64 expert cache.

Pass the resulting file explicitly to Caldera with --expert-profile. Groups
of eight are a locality hypothesis, not a hardware page or a speed estimate.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from qwen_bf16_encode import FIT_SHA256, TOKENS, TOP_K, require_fields
from qwen_bf16_shards import EXPERTS, LAYERS, REVISION, _unique

# Concatenation of the original BF16 fit captures layer-00.ids ... layer-39.ids.
ROUTES_SHA256 = "a3767843f22169084e9aa7b5a0414862d2cc402c5ec6d4ab3cf75088d100c74e"


def fit_routes(capture):
    """Verify all 40 layers before fitting. No need to load the BF16 activations."""
    digest = sha256()
    routes = []
    for layer in range(LAYERS):
        stem = capture / f"layer-{layer:02}"
        record = json.loads(stem.with_suffix(".json").read_bytes(), object_pairs_hook=_unique)
        require_fields(record, dict(layer=layer, revision=REVISION, tokens=TOKENS,
                                    fit_sha256=FIT_SHA256))
        path = stem.with_suffix(".ids")
        if path.stat().st_size != TOKENS * TOP_K * 2:
            raise ValueError(f"Wrong route size for {path}")
        raw = path.read_bytes()
        require_fields(record, dict(ids_sha256=sha256(raw).hexdigest()))
        digest.update(raw)
        routes.append(np.frombuffer(raw, "<u2").reshape(TOKENS, TOP_K))
    if digest.hexdigest() != ROUTES_SHA256:
        raise ValueError("Routes differ from the pinned BF16 fit captures")
    return routes


def layer_groups(ids):
    """Count all 28 unordered pairs per token and greedily group coactivations."""
    heat = np.bincount(ids.ravel(), minlength=EXPERTS)
    counts = np.zeros(EXPERTS * EXPERTS, dtype=np.int64)
    cols = ids.T.astype(np.int32, order="C")
    for i, col in enumerate(cols):
        for other in cols[:i]:
            counts += np.bincount(col * EXPERTS + other, minlength=counts.size)
    counts = counts.reshape(EXPERTS, EXPERTS)
    counts = counts + counts.T

    # Seed with the hottest unused expert. Break affinity ties by heat then ID.
    order = np.argsort(-heat, kind="stable")
    available = np.ones(EXPERTS, dtype=bool)
    groups = []
    for _ in range(EXPERTS // TOP_K):
        affinity = np.zeros(EXPERTS, dtype=np.int64)
        group = []
        for _ in range(TOP_K):
            affinity[~available] = -1
            expert = order[affinity[order].argmax()]
            group.append(int(expert))
            available[expert] = False
            affinity += counts[expert]
        groups.append(group)

    def together(blocks):
        return sum(int(counts[np.ix_(b, b)].sum()) for b in blocks) // 2

    return heat, groups, together(order.reshape(-1, TOP_K)), together(groups)


def profile_bytes(pairs):
    """Caldera core/expert_cache.cpp v1 header, ranked pairs and inverse table."""
    n = LAYERS * EXPERTS
    if len(pairs) != n or set(pairs) != {(l, e) for l in range(LAYERS) for e in range(EXPERTS)}:
        raise ValueError("Expected a complete Qwen4 expert permutation")
    table = np.empty((LAYERS, EXPERTS), dtype="<i4")
    for slot, pair in enumerate(pairs):
        table[pair] = slot
    header = struct.pack("<5I", 1, LAYERS, EXPERTS, n, n)
    return header + np.asarray(pairs, dtype="<u2").tobytes() + table.tobytes()


def build(capture, output, *, frequency_only=False):
    if output.exists():
        raise FileExistsError(output)
    ranked = []
    frequency = clustered = 0
    for layer, ids in enumerate(fit_routes(capture)):
        heat, groups, baseline, candidate = layer_groups(ids)
        if frequency_only:
            groups = np.argsort(-heat, kind="stable").reshape(-1, TOP_K).tolist()
        frequency += baseline
        clustered += candidate
        for group in groups:
            ranked.append((-int(heat[group].sum()), layer, group))
    pairs = [(layer, e) for _, layer, group in sorted(ranked) for e in group]
    raw = profile_bytes(pairs)
    with output.open("xb") as stream:
        stream.write(raw)
    total = LAYERS * TOKENS * TOP_K * (TOP_K - 1) // 2
    return dict(fit_sha256=FIT_SHA256, routes_sha256=ROUTES_SHA256,
                ordering="frequency" if frequency_only else "coactivation",
                selected_pair_fraction=(frequency if frequency_only else clustered) / total,
                profile_sha256=sha256(raw).hexdigest(), frequency_pair_fraction=frequency / total,
                cluster_pair_fraction=clustered / total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frequency-only", action="store_true",
                        help="Use heat alone inside each layer, keeping the global block ranking")
    args = parser.parse_args()
    print(json.dumps(build(args.capture, args.output, frequency_only=args.frequency_only), indent=2))
