"""Encode optional Qwen4 MTP experts from the same BF16 tensors as the rebuild."""
import argparse
import os
from pathlib import Path

import numpy as np

from qwen4_mtp_rebuild import checkpoint
from qwen_bf16_encode import (bf16, check_bank, check_encoder_imports, digest,
                              encode_layer, load_runtime, routed_rows)
from qwen_h64_mixed_probe import oracle, Q4_BYTES

TRACE = np.dtype([("pos", "<i4", 4), ("ids", "<i4", 8), ("x", "<f4", 2048)])
ENCODER = "3d3bea2a23ec609164d7bc459b186b2e64941044298e6194e65066e253c4627f"


def routes(path, gate):
    if not path:
        return (np.empty((0, 2048), dtype="<u2"), [np.empty(0, dtype=int)] * 256,
                np.zeros(256, dtype=np.int32))
    if not path.stat().st_size or path.stat().st_size % TRACE.itemsize:
        raise ValueError("Empty or truncated MTP trace")
    data = np.fromfile(path, dtype=TRACE)
    pos, ids, x = data["pos"], data["ids"], data["x"]
    if (ids.min() < 0 or ids.max() >= 256 or np.any(np.diff(np.sort(ids, axis=1)) == 0)
            or not np.isfinite(x).all() or np.any(np.max(np.abs(x), axis=1) == 0)
            or np.any(pos[:, 1] < 0) or np.any(pos[:, 1] >= pos[:, 3])
            or set(pos[:, 2]) != {0, 1, 2}):
        raise ValueError("Invalid MTP routes, activation rows or draft depths")
    sample = np.arange(0, len(data), max(1, len(data) // 1024))
    pred = np.argpartition(-(np.ascontiguousarray(x[sample]) @ bf16(gate).T), 7, axis=1)[:, :8]
    if (pred[:, :, None] == ids[sample, None, :]).any(axis=2).mean() <= .99:
        raise ValueError("MTP router disagrees with trace")
    from checkpoint import _round_bf16
    return _round_bf16(x), routed_rows(ids), np.bincount(ids.ravel(), minlength=256)


def encode(args):
    source, _, _, _ = checkpoint(args.caldera, args.checkpoint)

    def tensor(name):
        path, off, kind, shape, _ = source.t["mtp.layers.0.mlp." + name]
        if kind != "BF16":
            raise ValueError(name)
        return np.memmap(path, dtype="<u2", mode="r", offset=off, shape=tuple(shape))

    gu, down = tensor("experts.gate_up_proj"), tensor("experts.down_proj")
    if gu.shape != (256, 1024, 2048) or down.shape != (256, 2048, 512):
        raise ValueError("Unexpected MTP geometry")
    if args.q4:
        with args.out.open("xb") as f:
            for i in range(256):
                for role, m in zip(b"GUD", (gu[i, :512], gu[i, 512:], down[i])):
                    data = oracle(bf16(m))
                    if data.nbytes != Q4_BYTES or np.any(data[:, :2].view("<u2") > 0x6fff):
                        raise ValueError("Invalid Q4 matrix")
                    f.write((b"\0\0H64Q4" + bytes([role])).ljust(16, b"\0"))
                    f.write(data)
    else:
        x, rows, counts = routes(args.capture, tensor("gate.weight"))
        hip = Path(os.environ["HIP_PATH"]).resolve() / "bin"
        encoder = args.encoder.resolve(strict=True)
        if digest(encoder / "trellis_tiled.dll") != args.encoder_sha256.lower():
            raise ValueError("Unexpected encoder")
        with os.add_dll_directory(str(hip)):
            runtime, version = load_runtime(hip)
            library = check_encoder_imports(encoder / "trellis_tiled.dll")
            bank, _ = encode_layer(encoder, gu, down, x, rows, counts, args.encoder_sha256.lower())
            check_bank(bank)
        with args.out.open("xb") as f:
            bank.tofile(f)
        print(version, len(x), "steps,", np.count_nonzero(counts), "experts with routes")
    print(digest(args.out), args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("caldera", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--encoder-sha256", default=ENCODER)
    parser.add_argument("--capture", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--encoder", type=Path, help="HIP encoder directory for H64")
    group.add_argument("--q4", action="store_true")
    args = parser.parse_args()
    if args.capture and args.q4:
        parser.error("Calibration applies to H64 only")
    encode(args)
