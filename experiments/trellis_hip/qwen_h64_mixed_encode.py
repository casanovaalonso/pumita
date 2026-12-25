"""Encode selected Qwen4 expert projections from BF16 with the pinned HIP Q4 encoder."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from qwen_bf16_encode import FIT_SHA256, TOKENS, bf16, require_fields
from qwen_bf16_shards import layer_weights, load_inventory
from qwen_h64_contract import (EXPERTS, FORMAT, LAYERS, MID, TABLE_SHA256, digest,
                               reference, unique_object)
from qwen_h64_mixed_probe import Q4_BYTES, budget, hip_pack, oracle, rank, self_test
from qwen_hip_sdk import check_encoder_imports, load_runtime

MIXED = "trellis-h64-mixed-down-v1"


def encode_layer(down, counts, premium, pack, dest, *, full=0, gu=None):
    if type(premium) is not int or not 1 <= premium < EXPERTS:
        raise ValueError("Invalid premium count")
    if type(full) is not int or not 0 <= full <= premium or (full and gu is None):
        raise ValueError("Invalid full Q4 count")
    order = rank(counts)
    ids = np.flatnonzero(order < premium).tolist()
    h = hashlib.sha256()
    with dest.open("xb") as f:
        for i in ids:
            w = bf16(down[i])
            payload = pack(w)
            np.testing.assert_array_equal(payload, oracle(w))
            if payload.nbytes != Q4_BYTES or payload.dtype != np.uint8:
                raise ValueError("Incorrect Q4 payload")
            if not np.all(payload[:, :2].view("<u2") <= 0x6fff):
                raise ValueError("Q4 scale can overflow FP16")
            h.update(payload)
            f.write(payload)
    if dest.stat().st_size != premium * Q4_BYTES or digest(dest) != h.hexdigest():
        raise ValueError("Incomplete Q4 export")
    result = dict(ids=ids, sha256=h.hexdigest())
    if full:
        path = dest.with_name(dest.name.replace("layer-", "gu-"))
        chosen = np.flatnonzero(order < full).tolist()
        pairs = hashlib.sha256()
        with path.open("xb") as f:
            for i in chosen:
                for part in (gu[i, :MID], gu[i, MID:]):
                    weights = bf16(part)
                    data = pack(weights)
                    np.testing.assert_array_equal(data, oracle(weights))
                    if (data.nbytes != Q4_BYTES or data.dtype != np.uint8
                            or np.any(data[:, :2].view("<u2") > 0x6fff)):
                        raise ValueError("Incorrect Q4 gate/up payload")
                    f.write(data)
                    pairs.update(data)
        if path.stat().st_size != full * 2 * Q4_BYTES or digest(path) != pairs.hexdigest():
            raise ValueError("Incomplete Q4 gate/up export")
        result.update(full_ids=chosen, gu_sha256=pairs.hexdigest())
    return result


def matrix_budget(premium, full):
    if not 0 <= full <= premium < EXPERTS:
        raise ValueError("Inconsistent quotas")
    matrices = premium + 2 * full
    extra = LAYERS * matrices * (Q4_BYTES + 16 - 294912)
    total = budget(0)["expert_bytes"] + extra
    return dict(extra_bytes=extra, expert_bytes=total, bpw=total*8/(3*LAYERS*EXPERTS*1048576))


def run(a):
    if not os.environ.get("HIP_VISIBLE_DEVICES", "").isdecimal():
        raise ValueError("Select exactly one GPU")
    a.out.mkdir(parents=True, exist_ok=False)
    inv = load_inventory(a.root, a.inventory)
    source, receipt = reference(a.banks)
    with os.add_dll_directory(str(Path(os.environ["HIP_PATH"]).resolve() / "bin")):
        runtime, version = load_runtime(Path(os.environ["HIP_PATH"]).resolve() / "bin")
        lib = check_encoder_imports(a.dll)
        pack = hip_pack(lib)
        self_test(pack)
        manifest = dict(format=MIXED, table_sha256=TABLE_SHA256, premium=a.premium,
                        bank_manifest=receipt, inventory_sha256=digest(a.inventory),
                        revision=inv["revision"], fit_sha256=FIT_SHA256, layers={},
                        runtime=version, hip_sha256=digest(Path(runtime._name)),
                        dll_sha256=digest(a.dll), script_sha256=digest(Path(__file__)),
                        full=a.full, budget=matrix_budget(a.premium, a.full), selection="descending_counts_then_id")
        for i in range(LAYERS):
            raw = (a.banks / f"layer-{i:02}.json").read_bytes()
            info = json.loads(raw, object_pairs_hook=unique_object)
            require_fields(info, dict(layer=i, format=FORMAT, revision=inv["revision"],
                                      index_sha256=inv["index_sha256"], tokens=TOKENS,
                                      fit_sha256=FIT_SHA256, bank_sha256=source["layers"][str(i)],
                                      table_sha256=TABLE_SHA256))
            gu, down, _ = layer_weights(a.root, inv, i)
            result = encode_layer(down, info["calibration_counts"], a.premium, pack,
                                  a.out / f"layer-{i:02}.bin", full=a.full, gu=gu)
            result["calibration_sha256"] = hashlib.sha256(raw).hexdigest()
            manifest["layers"][str(i)] = result
            print("Verified", i, result["sha256"], flush=True)
    with (a.out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "inventory", "banks", "dll", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--premium", type=int, required=True, choices=range(1, EXPERTS))
    cli.add_argument("--full", type=int, default=0, help="Within premium, also upgrade gate and up")
    run(cli.parse_args())
