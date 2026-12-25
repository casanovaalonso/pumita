"""Local HIP Q4 down-projection trial on fixed H64 traces. Never writes a serving pack."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from qwen_bf16_encode import FIT_SHA256, TOKENS, TOP_K, bf16, check_bank, require_fields
from qwen_bf16_expert_error import Error, decode, project, read_trace
from qwen_bf16_shards import layer_weights, load_inventory
from qwen_h64 import load_levels
from qwen_h64_contract import (BANK_BYTES, EXPERTS, FORMAT, LAYERS, MATRIX_BYTES, MID,
                               TABLE_SHA256, WIDTH, digest, reference, unique_object)
from qwen_hip_sdk import check_encoder_imports, load_runtime

Q4_BYTES = WIDTH * MID // 64 * 34


def budget(premium):
    if type(premium) is not int or not 0 <= premium <= EXPERTS:
        raise ValueError("Invalid premium count")
    extra = LAYERS * premium * (Q4_BYTES - MATRIX_BYTES)
    payload = LAYERS * BANK_BYTES + extra
    return dict(extra_bytes=extra, expert_bytes=payload,
                bpw=payload*8/(3*LAYERS*EXPERTS*WIDTH*MID))


def rank(counts):
    if (not isinstance(counts, list) or len(counts) != EXPERTS
            or any(type(n) is not int or not 0 <= n <= TOKENS for n in counts)
            or sum(counts) != TOKENS*TOP_K):
        raise ValueError("Invalid calibration counts")
    order = np.argsort(-np.asarray(counts, dtype=np.int64), kind="stable")
    return np.argsort(order)


def oracle(x):
    """Independent host reference for the 64-weight, 34-byte diagnostic block."""
    a = np.asarray(x, dtype="<f4").reshape(-1, 64)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite input")
    scales = np.maximum(-a.min(1)/8, a.max(1)/7)
    with np.errstate(over="ignore"):
        scales = np.where((a == 0).all(axis=1), 1, np.maximum(scales, 2.**-24)).astype("<f2")
    if not np.isfinite(scales).all():
        raise ValueError("Unrepresentable scale")
    q = np.clip(np.rint(a / scales.astype("f")[:, None]), -8, 7).astype("i") + 8
    out = np.empty((len(a), 34), "u1")
    out[:, :2] = scales.view("u1").reshape(-1, 2)
    out[:, 2:] = q[:, ::2] | (q[:, 1::2] << 4)
    return out


def unpack(blocks):
    if blocks.dtype != np.uint8 or blocks.ndim != 2 or blocks.shape[1] != 34:
        raise ValueError("Invalid Q4 geometry")
    scales = blocks[:, :2].view("<f2").astype("f")
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Bad Q4 scale")
    q = np.empty((len(blocks), 64), "f")
    q[:, ::2] = blocks[:, 2:] & 15
    q[:, 1::2] = blocks[:, 2:] >> 4
    return (q - 8)*scales


def hip_pack(library):
    fn = library.qwen_pack_q4
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    fn.restype = ct.c_int

    def pack(x):
        a = np.ascontiguousarray(x, dtype=np.float32)
        if a.size % 64 or not 0 < a.size // 64 <= WIDTH*MID//64:
            raise ValueError("Expected complete blocks up to one down matrix")
        result = np.empty((a.size//64, 34), "u1")
        status = fn(a.ctypes.data, result.ctypes.data, len(result))
        if status == -2:
            raise ValueError("Nonfinite input or invalid FP16 scale")
        if status:
            raise RuntimeError(f"HIP pack failed with status {status}")
        return result

    return pack


def self_test(pack):
    cases = np.random.default_rng(9070).normal(size=(127, 64)).astype("f")
    cases[0] = 0
    cases[1] = np.resize([-8., -3.5, -2.5, 0., .5, 1.5, 7.], 64)
    cases[2] *= 2.**-25
    expected = oracle(cases)
    for _ in range(2):
        np.testing.assert_array_equal(pack(cases), expected)
    for bad in (np.nan, np.inf, -np.inf, 1e15):
        try:
            pack(np.full(64, bad, "f"))
        except ValueError:
            continue
        raise ValueError(f"GPU accepted invalid block {bad}")


def policies(frequency_rank, sizes, seed, draws):
    if not sizes or len(set(sizes)) != len(sizes) or not all(0 < k < EXPERTS for k in sizes):
        raise ValueError("Choose distinct mixed counts from 1 to 255")
    rng = np.random.default_rng(seed)
    ranks = [rng.permutation(EXPERTS) for _ in range(draws)]
    masks = {"h64": np.zeros(EXPERTS, bool), "all_down_q4": np.ones(EXPERTS, bool)}
    for k in sizes:
        masks[f"top_{k}"] = frequency_rank < k
        for i, permutation in enumerate(ranks):
            masks[f"random_{k}_{i}"] = permutation < k
    return masks


def trial(x, ids, weights, masks, get_pair, pack, totals):
    # The same inputs, projection arithmetic and order of addition in every branch.
    ref = np.zeros_like(x, dtype="d")
    estimates = {name: np.zeros_like(ref) for name in masks}
    payload = hashlib.sha256()
    for expert in np.unique(ids):
        row, slot = np.where(ids == expert)
        original, quant = get_pair(expert)
        y = project(x[row], original)[3]
        _, _, hidden, base = project(x[row], quant)
        raw = pack(original[2])
        # Every trial matrix is checked byte for byte before it contributes.
        np.testing.assert_array_equal(raw, oracle(original[2]))
        payload.update(int(expert).to_bytes(2, "little"))
        payload.update(raw)
        alternative = hidden @ unpack(raw).reshape(original[2].shape).T
        p = weights[row, slot, None].astype("d")
        ref[row] += p*y
        for name, mask in masks.items():
            estimates[name][row] += p*(alternative if mask[expert] else base)
    local = {}
    for name, value in estimates.items():
        err = Error()
        err.add(ref, value)
        totals.setdefault(name, Error()).add(ref, value)
        local[name] = dict(err.report(), premium_hits=int(masks[name][ids].sum()))
    return dict(metrics=local, active_experts=len(np.unique(ids)), q4_sha256=payload.hexdigest())


def experiment(args, pack):
    table = load_levels()
    manifest, receipt = reference(args.banks)
    inv = load_inventory(args.root, args.inventory)
    layers = list(range(LAYERS))
    inputs, hashes = read_trace(args.trace, args.rows, layers, first=args.trace_start)
    result = dict(schema="h64-mixed-down-diagnostic-v1", rows=args.rows, first=args.trace_start,
                  manifest_sha256=receipt, inventory_sha256=digest(args.inventory), files=hashes,
                  table_sha256=TABLE_SHA256, layers=[], seed=args.seed, draws=args.draws,
                  budget={k: budget(k) for k in (0, *args.premium, EXPERTS)})
    totals = {}
    for i in layers:
        path = args.banks / f"layer-{i:02}.bin"
        expected = manifest["layers"][str(i)]
        if path.stat().st_size != BANK_BYTES or digest(path) != expected:
            raise ValueError(f"Bad bank {i}")
        receipt = path.with_suffix(".json").read_bytes()
        meta = json.loads(receipt, object_pairs_hook=unique_object)
        require_fields(meta, dict(layer=i, format=FORMAT, revision=inv["revision"],
                                  index_sha256=inv["index_sha256"], tokens=TOKENS,
                                  fit_sha256=FIT_SHA256, bank_sha256=expected, table_sha256=TABLE_SHA256))
        frequency = rank(meta["calibration_counts"])
        masks = policies(frequency, args.premium, [args.seed, i], args.draws)
        bank = np.memmap(path, mode="r", dtype="u1", shape=(EXPERTS, 3, MATRIX_BYTES))
        check_bank(bank)
        gu, down, _ = layer_weights(args.root, inv, i)

        def get_pair(e):
            src = bf16(gu[e, :MID]), bf16(gu[e, MID:]), bf16(down[e])
            return src, tuple(decode(b, w.shape, table) for b, w in zip(bank[e], src))

        evidence = trial(*inputs[i], masks, get_pair, pack, totals)
        result["layers"].append(dict(layer=i, calibration_receipt=hashlib.sha256(receipt).hexdigest(),
                                     frequency_order=np.argsort(frequency).tolist(), **evidence))
        print("Verified", i, evidence["active_experts"], flush=True)
    result["metrics"] = {name: err.report() for name, err in totals.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for arg in ("root", "inventory", "banks", "trace", "dll", "out"):
        parser.add_argument("--"+arg, required=True, type=Path)
    parser.add_argument("--premium", type=int, nargs="+", default=[96, 192])
    parser.add_argument("--rows", type=int, choices=range(1, 65), default=16)
    parser.add_argument("--trace-start", type=int, default=175)
    parser.add_argument("--seed", type=int, default=9070)
    parser.add_argument("--draws", type=int, choices=range(1, 65), default=16)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report")
    if not os.environ.get("HIP_VISIBLE_DEVICES", "").isdecimal():
        parser.error("Select a single HIP device")
    sdk = Path(os.environ["HIP_PATH"]).resolve()/"bin"
    with os.add_dll_directory(str(sdk)):
        runtime, version = load_runtime(sdk)
        lib = check_encoder_imports(args.dll)
        pack = hip_pack(lib)
        self_test(pack)
        result = experiment(args, pack)
        result.update(runtime=version, hip_sha256=digest(Path(runtime._name)),
                      dll_sha256=digest(args.dll), script_sha256=digest(Path(__file__)),
                      numpy=np.__version__, gpu=os.environ["HIP_VISIBLE_DEVICES"])
    data = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(data+"\n")


if __name__ == "__main__":
    main()
