"""Encode one Qwen4 BF16 expert bank using the BF16 teacher's top-eight routes."""
import argparse
from contextlib import ExitStack
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from qwen_h64_contract import FORMAT
from qwen_hip_sdk import check_encoder_imports, load_runtime
from qwen_h64 import (BATCH, SIZE, TABLE_SHA256, check_repeat, encode, hidden, moment,
                      open_encoders)
from qwen_bf16_shards import (EXPERTS, LAYERS, MID, REVISION, WIDTH, _unique,
                              layer_weights, load_inventory)

ROOT = Path(__file__).resolve().parents[2]
FIT_SHA256 = "72baeb4249e7df55d75b34ff83b7a588194a5cecc0431ae67e2e2217a621f90b"
TOKENS, TOP_K = 262144, 8


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def bf16(x):
    return (x.astype("<u4") << 16).view("<f4")


def require_fields(record, expected):
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")
    for key, value in expected.items():
        if type(record.get(key)) is not type(value) or record[key] != value:
            raise ValueError(f"Missing or mismatched {key}")


def read_capture(folder, inv, layer):
    stem = folder / f"layer-{layer:02}"
    record = json.loads(stem.with_suffix(".json").read_bytes(), object_pairs_hook=_unique)
    meta = dict(layer=layer, tokens=TOKENS, revision=REVISION,
                index_sha256=inv["index_sha256"], fit_sha256=FIT_SHA256)
    require_fields(record, meta)

    def read(suffix, width, key):
        path = stem.with_suffix(suffix)
        if path.stat().st_size != TOKENS * width * 2:
            raise ValueError(f"Wrong capture size for {path}")
        data = np.memmap(path, mode="r", dtype="<u2", shape=(TOKENS, width))
        meta[key] = sha256(data).hexdigest()
        require_fields(record, {key: meta[key]})
        return data

    ids = read(".ids", TOP_K, "ids_sha256")
    if ids.max() >= EXPERTS:
        raise ValueError("Expert ID out of range")
    if (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError("Teacher routes contain duplicate IDs")
    x = read(".bf16", WIDTH, "inputs_sha256")
    for i in range(0, TOKENS, 4096):
        if ((x[i:i+4096] & 0x7f80) == 0x7f80).any():
            raise ValueError("Nonfinite BF16 activations")
    return x, ids, meta


def routed_rows(ids):
    """Keep token order within each expert, including empty expert groups."""
    counts = np.bincount(ids.ravel(), minlength=EXPERTS)
    rows = np.argsort(ids, axis=None, kind="stable") // TOP_K
    return np.split(rows, counts.cumsum()[:-1])


def check_bank(bank):
    if bank.shape != (EXPERTS, 3, SIZE) or bank.dtype != np.uint8:
        raise ValueError("Wrong bank geometry")
    scales = bank.reshape(-1, 18)[:, :2].view("<u2")
    # Match the reader's conservative finite FP16 prefill limit of 2474.
    if scales.min() == 0 or scales.max() > 0x68d5:
        raise ValueError("Invalid FP16 scale")


def resume(out, meta):
    stem = out / f"layer-{meta['layer']:02}"
    receipt = stem.with_suffix(".json")
    if not receipt.exists():
        return None
    record = json.loads(receipt.read_bytes(), object_pairs_hook=_unique)
    require_fields(record, dict(meta, bank_bytes=EXPERTS * 3 * SIZE))
    path = stem.with_suffix(".bin")
    if not path.is_file() or path.stat().st_size != record["bank_bytes"]:
        raise ValueError("Missing or incomplete bank")
    bank = np.memmap(path, mode="r", dtype="u1", shape=(EXPERTS, 3, SIZE))
    check_bank(bank)
    if record.get("bank_sha256") != sha256(bank).hexdigest():
        raise ValueError("Bank hash mismatch")
    return record


def atomic_write(path, data):
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def publish(out, meta, bank):
    check_bank(bank)
    record = dict(meta, bank_sha256=sha256(bank).hexdigest(), bank_bytes=bank.nbytes)
    raw = json.dumps(record, indent=2, allow_nan=False).encode()
    stem = out / f"layer-{meta['layer']:02}"
    path = stem.with_suffix(".bin")
    # A previous interruption can leave a complete bank without its receipt.
    # Recover only after an independent re-encode produces identical bytes.
    if not path.exists():
        atomic_write(path, bank)
    if digest(path) != record["bank_sha256"]:
        raise ValueError("Bank hash mismatch before publication")
    atomic_write(stem.with_suffix(".json"), raw)
    return record


def encode_layer(directory, gu, down, x, rows, counts, expected_dll):
    start = perf_counter()
    bank = np.empty((EXPERTS, 3, SIZE), "u1")
    costs = np.zeros(2)
    with ExitStack() as stack:
        sessions, dll = open_encoders(stack, directory, 3, circular=True)
        if dll != expected_dll:
            raise ValueError("Encoder changed during setup")
        for offset in range(0, EXPERTS, BATCH):
            group = slice(offset, offset+BATCH)
            w, d = bf16(gu[group]), bf16(down[group])
            g = np.empty((BATCH, WIDTH, WIDTH), "f")
            h = np.empty((BATCH, MID, MID), "f")
            for k, indices in enumerate(rows[group]):
                a = bf16(x[indices])
                g[k] = moment(a)
                h[k] = moment(hidden(a, w[k, :MID], w[k, MID:]))
            for session, weight, gram, cols in (
                    (sessions[0], w, g, slice(0, 2)), (sessions[1], d, h, slice(2, 3))):
                payload, cost = encode(session, weight, gram, counts[group], device_adaptive=True)
                costs += cost
                if offset == 0:
                    check_repeat(payload, encode(session, weight, gram, counts[group],
                                                 device_adaptive=True)[0])
                bank[group, cols] = payload
            print("Encoded", offset+BATCH, round(perf_counter()-start, 2), flush=True)
    return bank, dict(seconds_with_moments_and_first_batch_repeat=perf_counter()-start,
                      prepare_seconds=costs[0], encode_seconds=costs[1])


def run(args):
    if args.capture.resolve() == args.out.resolve():
        raise ValueError("Use separate capture and output directories")
    # Keep the explicitly loaded runtime alive throughout both HIP sessions.
    hip_bin = Path(os.environ["HIP_PATH"]).resolve()/"bin"
    with os.add_dll_directory(str(hip_bin)):
        runtime, version = load_runtime(hip_bin)
        _encoder = check_encoder_imports(args.encoder/"trellis_tiled.dll")
    print("HIP runtime", version, runtime._name, flush=True)
    inv = load_inventory(args.root, args.inventory)
    gu, down, router = layer_weights(args.root, inv, args.layer)
    x, ids, meta = read_capture(args.capture, inv, args.layer)
    rows = routed_rows(ids)
    counts = np.array(list(map(len, rows)))
    shards = {Path(t.filename).name for t in (gu, down, router)}
    meta.update(format=FORMAT, source="BF16", captures="BF16",
                hip_runtime=version, hip_sha256=digest(Path(runtime._name)),
                encoder_sha256=digest(args.encoder/"trellis_tiled.dll"), table_sha256=TABLE_SHA256,
                shard_sha256={k: inv["shards"][k]["sha256"] for k in sorted(shards)},
                router_sha256=sha256(router).hexdigest(), calibration_counts=counts.tolist(),
                unseen=np.flatnonzero(counts == 0).tolist(), mode=3, device_adaptive=True)
    args.out.mkdir(parents=True, exist_ok=True)
    record = resume(args.out, meta)
    if record is None:
        bank, timings = encode_layer(args.encoder, gu, down, x, rows, counts, meta["encoder_sha256"])
        record = publish(args.out, {**meta, **timings}, bank)
    else:
        print("Verified existing bank", args.layer)
    print("Layer", args.layer, "bank", record["bank_sha256"], flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inventory", "capture", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True, choices=range(LAYERS))
    parser.add_argument("--encoder", type=Path, default=ROOT/"build/trellis-hip/qwen-quality/hip721/refined")
    run(parser.parse_args())
