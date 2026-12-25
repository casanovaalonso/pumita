"""Evaluate per-expert down scale changes without writing or promoting a bank."""
import argparse
from pathlib import Path
import json
import numpy as np

from qwen_bf16_expert_error import (Error, EXPERTS, MID, SIZE, WIDTH, bf16, check_bank,
                                    decode, digest, layer_weights, load_inventory,
                                    load_levels, project, read_probe, reference)
from qwen_h64_contract import TABLE_SHA256


def fit_gain(original, estimate):
    """Least squares through the origin, unchanged for unseen or zero-energy estimates."""
    if original.shape != estimate.shape or not np.isfinite(original).all() or not np.isfinite(estimate).all():
        raise ValueError("Invalid projected values")
    a, b = original.astype("d"), estimate.astype("d")
    energy = np.sum(b*b)
    gain = float(np.sum(a*b)/energy) if energy else 1.
    return gain if np.isfinite(gain) and gain > 0 else 1.


def rescale(payload, gain):
    """Round to the actual little-endian FP16 scale field. Keep invalid candidates unchanged."""
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Invalid gain")
    out = payload.copy()
    scale = out.reshape(-1, 18)[:, :2].view("<f2")
    with np.errstate(over="ignore"):
        candidate = (scale.astype("d")*gain).astype("<f2")
    if np.any((candidate.view("<u2") == 0) | (candidate.view("<u2") > 0x68d5)):
        return out, False
    scale[:] = candidate
    return out, True


def evaluate(root, inventory, banks, capture):
    inv = load_inventory(root, inventory)
    manifest, receipt = reference(banks)
    inputs, hashes = read_probe(capture, 512, [0, 1, 2], inv)
    table = load_levels()
    report = dict(schema="h64-down-fit-v1", split=256, inputs=hashes, manifest_sha256=receipt,
                  inventory_sha256=digest(inventory), table_sha256=TABLE_SHA256,
                  script_sha256=digest(Path(__file__)), layers=[])
    total = {}
    for layer, (x, ids, _) in inputs.items():
        path = banks/f"layer-{layer:02}.bin"
        if path.stat().st_size != EXPERTS*3*SIZE or digest(path) != manifest["layers"][str(layer)]:
            raise ValueError("Unverified bank")
        bank = np.memmap(path, mode="r", dtype="u1", shape=(EXPERTS, 3, SIZE))
        check_bank(bank)
        gu, down, _ = layer_weights(root, inv, layer)
        local, gains = {}, {}
        for e in np.unique(ids):
            row = np.where(ids == e)[0]
            ref = (bf16(gu[e, :MID]), bf16(gu[e, MID:]), bf16(down[e]))
            q = tuple(decode(payload, matrix.shape, table) for payload, matrix in zip(bank[e], ref))
            y = project(x[row], ref)[3]
            _, _, h, z = project(x[row], q)
            train = row < 256
            gain = fit_gain(y[train], z[train])
            raw, accepted = rescale(bank[e, 2], gain)
            adjusted = h @ decode(raw, (WIDTH, MID), table).T if gain != 1 and accepted else z
            def loss(prediction):
                return np.sum((prediction[train].astype("d") - y[train])**2)
            applied = accepted and gain != 1 and loss(adjusted) < loss(z)
            if not applied:
                adjusted = z
            gains[str(e)] = dict(gain=gain, valid=accepted, applied=bool(applied), fit=int(train.sum()), test=int((~train).sum()))
            for label, mask in (("fit", train), ("test", ~train)):
                if mask.any():
                    for variant, value in (("uniform", z), ("adjusted", adjusted)):
                        for metrics in (local, total):
                            metrics.setdefault(label+"_"+variant, Error()).add(y[mask], value[mask])
        report["layers"].append(dict(layer=layer, gains=gains, metrics={k:v.report() for k,v in local.items()}))
    report["metrics"] = {k:v.report() for k,v in total.items()}
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "inventory", "banks", "capture", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Use a new report")
    result = evaluate(args.root, args.inventory, args.banks, args.capture)
    data = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(data+"\n")
    print(json.dumps(result["metrics"], indent=2))