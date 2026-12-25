"""CPU expert fidelity on fixed decode routes, teacher captures or synthetic inputs.

Both branches use NumPy FP32 products. BF16 denotes the source weights,
not rounded intermediates. This is a local replay, not an end-to-end score.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from qwen_bf16_encode import TOP_K, bf16, check_bank, digest, require_fields
from qwen_bf16_shards import EXPERTS, LAYERS, MID, WIDTH, _unique, layer_weights, load_inventory
from qwen_bf16_verify_banks import reference
from qwen_h64 import SIZE, TABLE_SHA256, load_levels
from qwen_moment_parity import _circular

PROBE_FIT = "87b201454f9fa0031e223b7291f695464c9111288db42983d55ef29c8399c82f"
WALSH = np.array([[(-1.)**((i & j).bit_count()) / 8 for j in range(64)] for i in range(64)])


def inverse(y):
    """Undo the signed, interleaved H64 basis in FP64 before rounding to FP32."""
    rows, cols = y.shape
    k = np.arange(1, cols+1, dtype="uint32")
    neg = ((k*2654435761) ^ (k*k*2246822519)) >> 31
    grouped = y.reshape(rows, -1, 64) @ WALSH
    return grouped.transpose(0, 2, 1).reshape(rows, cols) * np.where(neg, -1., 1.)


def decode(payload, shape, table):
    rotated = _circular(payload.reshape(-1, 18), table)
    return inverse(rotated.reshape(shape)).astype("f")


def read_probe(folder, rows, layers, inv):
    """The two-window BF16 fit probe saved selected IDs but no routing weights."""
    if rows > 512:
        raise ValueError("BF16 probe has only 512 rows")
    inputs, hashes = {}, {}
    for layer in layers:
        stem = folder / f"layer-{layer:02}"
        data = {}
        for ext in (".json", ".bf16", ".ids"):
            path = stem.with_suffix(ext)
            data[ext] = path.read_bytes()
            hashes[path.name] = sha256(data[ext]).hexdigest()
        meta = json.loads(data[".json"], object_pairs_hook=_unique)
        require_fields(meta, dict(layer=layer, tokens=512, fit_sha256=PROBE_FIT,
                                  revision=inv["revision"], index_sha256=inv["index_sha256"],
                                  inputs_sha256=hashes[stem.name+".bf16"],
                                  ids_sha256=hashes[stem.name+".ids"]))
        x = bf16(np.frombuffer(data[".bf16"], "<u2").reshape(512, WIDTH))
        ids = np.frombuffer(data[".ids"], "<u2").reshape(512, TOP_K)
        if (not np.isfinite(x).all() or ids.max() >= EXPERTS
                or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
                or np.bincount(ids.ravel(), minlength=EXPERTS).tolist() != meta["counts"]):
            raise ValueError("Invalid BF16 probe activations or expert IDs")
        inputs[layer] = (x[:rows], ids[:rows], None)
    return inputs, hashes


def read_trace(folder, rows, layers, first=None):
    """Single-token dec-POS-01 snapshots, each layer [mixed, bo, mixed, ids, w]."""
    files = []
    for path in folder.glob("dec-*.bin"):
        match = re.fullmatch(r"dec-(\d+)-01\.bin", path.name)
        if not match:
            raise ValueError(f"Expected single-token decode snapshots: {path}")
        files.append((int(match[1]), path))
    if first is not None:
        files = [(pos, path) for pos, path in files if pos >= first]
    files = sorted(files)[:rows]
    if first is not None and (not files or files[0][0] != first):
        raise ValueError(f"Missing requested trace position {first}")
    if len(files) != rows or any(b[0] != a[0]+1 for a, b in zip(files, files[1:])):
        raise ValueError("Expected consecutive decode positions covering requested rows")
    hashes, data = {}, []
    stride = 3*WIDTH + 2*TOP_K
    for _, path in files:
        raw = path.read_bytes()
        if len(raw) != LAYERS*stride*4:
            raise ValueError(f"Invalid trace size: {path}")
        hashes[path.name] = sha256(raw).hexdigest()
        data.append(np.frombuffer(raw, "<f4").reshape(LAYERS, stride)[layers, 2*WIDTH:])
    records = np.stack(data, axis=1)
    x = records[:, :, :WIDTH]
    ids = records[:, :, WIDTH:WIDTH+TOP_K].view("<i4")
    weights = records[:, :, WIDTH+TOP_K:]
    if (not np.isfinite(x).all() or ids.min() < 0 or ids.max() >= EXPERTS
            or (np.diff(np.sort(ids, axis=2), axis=2) == 0).any()
            or (weights < 0).any() or not np.allclose(weights.sum(2), 1, atol=1e-6, rtol=0)):
        raise ValueError("Invalid decode activations, expert IDs or routing weights")
    return dict(zip(layers, zip(x, ids, weights))), hashes


class Error:
    """Pool squared norms across observations before taking their ratio."""
    def __init__(self):
        self.ref = self.delta = self.dot = self.candidate = self.maximum = 0.
        self.count = 0

    def add(self, a, b):
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Invalid projection pair")
        a, b = a.astype("d", copy=False), b.astype("d", copy=False)
        diff = b - a
        self.ref += float(np.sum(a*a))
        self.candidate += float(np.sum(b*b))
        self.dot += float(np.sum(a*b))
        self.delta += float(np.sum(diff*diff))
        self.maximum = max(self.maximum, float(np.max(np.abs(diff))))
        self.count += a.size

    def report(self):
        scale = (self.ref*self.candidate)**0.5
        return dict(count=self.count, max_abs=self.maximum,
                    relative_l2=(self.delta/self.ref)**0.5 if self.ref else (None if self.delta else 0.),
                    cosine=self.dot/scale if scale else None)


def swiglu(g, u):
    return (g / (1 + np.exp(-np.clip(g, -80, 80)))) * u


def project(x, matrices):
    gate, up, down = matrices
    g, u = x @ gate.T, x @ up.T
    h = swiglu(g, u)
    return g, u, h, h @ down.T


def measure(x, ids, weights, get_pair, totals):
    """Each routed expert contributes once per token to the projection errors."""
    metrics = {}
    counts = {}
    if weights is not None:
        # Keep the original token order while sorting expert jobs for weight reuse.
        mixed_ref = np.zeros_like(x, dtype="d")
        mixed = {name: np.zeros_like(mixed_ref) for name in
                 ("output", "restore_gate", "restore_up", "restore_down")}

    def record(name, a, b):
        error = metrics.setdefault(name, Error())
        error.add(a, b)
        totals.setdefault(name, Error()).add(a, b)

    for expert in np.unique(ids):
        row, slot = np.where(ids == expert)
        counts[str(expert)] = len(row)
        original, decoded = get_pair(int(expert))
        ref = project(x[row], original)
        quant = project(x[row], decoded)
        for name, a, b in zip(("gate", "up", "swiglu", "output"), ref, quant):
            record(name, a, b)
        record("down_isolated", ref[3], ref[2] @ decoded[2].T)
        restored = {
            "restore_gate": swiglu(ref[0], quant[1]) @ decoded[2].T,
            "restore_up": swiglu(quant[0], ref[1]) @ decoded[2].T,
            "restore_down": quant[2] @ original[2].T,
        }
        for name, result in restored.items():
            record(name, ref[3], result)
        if weights is not None:
            p = weights[row, slot, None].astype("d")
            mixed_ref[row] += ref[3]*p
            mixed["output"][row] += quant[3]*p
            for name, result in restored.items():
                mixed[name][row] += result*p
    if weights is not None:
        for name, result in mixed.items():
            record("weighted_"+name, mixed_ref, result)
    return dict(expert_rows=counts, metrics={k: v.report() for k, v in metrics.items()})


def run(args):
    if (args.rows < 1 or len(set(args.layers)) != len(args.layers)
            or any(i not in range(LAYERS) for i in args.layers)):
        raise ValueError("Expected positive rows and distinct valid layers")
    if args.trace_start is not None and (not args.trace or args.trace_start < 0):
        raise ValueError("--trace-start requires --trace and a nonnegative position")
    table = load_levels()
    manifest, manifest_hash = reference(args.banks)
    inv = load_inventory(args.root, args.inventory)
    report = dict(schema="qwen-bf16-expert-error-v1", rows=args.rows, layers=[],
                  evaluator_sha256=digest(Path(__file__)), numpy=np.__version__,
                  root=str(args.root.resolve()), banks=str(args.banks.resolve()),
                  manifest_sha256=manifest_hash, table_sha256=TABLE_SHA256,
                  inventory_sha256=digest(args.inventory), revision=inv["revision"],
                  arithmetic="FP32 projections, FP64 routing sums and error statistics")
    if not args.synthetic and args.experts:
        raise ValueError("Replay requires all routed experts")
    if args.capture:
        inputs, hashes = read_probe(args.capture, args.rows, args.layers, inv)
        report.update(inputs="bf16_teacher_fit_probe", capture=str(args.capture.resolve()),
                      fit_sha256=PROBE_FIT, files=hashes)
    elif args.trace:
        inputs, hashes = read_trace(args.trace, args.rows, args.layers, args.trace_start)
        report.update(inputs="fixed_decode_routes", trace=str(args.trace.resolve()), files=hashes)
    else:
        experts = args.experts
        if not experts or len(set(experts)) != len(experts) or any(
                i not in range(EXPERTS) for i in experts):
            raise ValueError("Synthetic probes require distinct valid --experts")
        report.update(inputs="synthetic_standard_normal", seed=args.seed, experts=experts)
        x = np.random.default_rng(args.seed).standard_normal((args.rows, WIDTH), dtype="f")
        inputs = {i: (x, np.broadcast_to(experts, (args.rows, len(experts))), None)
                  for i in args.layers}

    totals = {}
    for layer in args.layers:
        path = args.banks / f"layer-{layer:02}.bin"
        bank_hash = manifest["layers"][str(layer)]
        if path.stat().st_size != EXPERTS*3*SIZE or digest(path) != bank_hash:
            raise ValueError(f"Invalid H64 bank: {path}")
        bank = np.memmap(path, mode="r", dtype="u1", shape=(EXPERTS, 3, SIZE))
        check_bank(bank)
        gu, down, _ = layer_weights(args.root, inv, layer)

        def get_pair(expert):
            original = (bf16(gu[expert, :MID]), bf16(gu[expert, MID:]), bf16(down[expert]))
            decoded = tuple(decode(payload, matrix.shape, table)
                            for payload, matrix in zip(bank[expert], original))
            return original, decoded

        result = measure(*inputs[layer], get_pair, totals)
        report["layers"].append(dict(layer=layer, bank_sha256=bank_hash, **result))
        print(f"Layer {layer}: {len(result['expert_rows'])} experts", flush=True)
    report["metrics"] = {k: v.report() for k, v in totals.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "inventory", "banks", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--layers", nargs="+", type=int, required=True)
    parser.add_argument("--rows", type=int, default=16)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", type=Path)
    parser.add_argument("--trace-start", type=int, help="First absolute decode position (default: earliest snapshot)")
    source.add_argument("--capture", type=Path, help="BF16 probe-2, unweighted fit rows")
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--experts", nargs="+", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    report = run(args)
    data = json.dumps(report, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
