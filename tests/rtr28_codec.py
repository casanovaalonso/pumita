"""Compare Vulkan RTR matvecs with the pinned upstream CPU decoder, one expert per layer."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from vk_engine import Device, ROOT

UPSTREAM_REVISION = "2de6663dd2d704337b6eecae820d210734825814"
DIM, INTER, EXPERTS = 768, 4096, 512
SEED = 42
TOLERANCE = 1e-4


def verified_codecs(checkout):
    git = ["git", "-C", str(checkout)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output([*git, "status", "--porcelain", "--", "runtime_cuda", "runtime_mlx"])
    if revision != UPSTREAM_REVISION or changes:
        raise ValueError(f"{checkout}: expected a clean runtime_cuda and runtime_mlx at {UPSTREAM_REVISION}")
    sys.path.insert(0, str(checkout.resolve()))
    from runtime_cuda.mistral5 import codecs

    return codecs


def verify_file(file, expected):
    if file.stat().st_size != expected["bytes"]:
        raise ValueError(f"{file}: size differs from pinned manifest")
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
            raise ValueError(f"{file}: SHA-256 differs from pinned manifest")


def upload(device, offset, raw):
    device.up[:len(raw)] = raw
    device.send(offset, len(raw))


def compare(device, codecs, bank, entry, expert, inputs, rotated, table):
    rate = entry["rate"]
    record_bytes = entry["record_bytes"]
    if record_bytes != codecs.expert_bytes(DIM, INTER, rate):
        raise ValueError(f"{bank}: unexpected {rate} record stride")

    with bank.open("rb") as stream:
        stream.seek(expert * record_bytes)
        raw = bytearray(stream.read(record_bytes))
    if len(raw) != record_bytes:
        raise ValueError(f"{bank}: truncated expert {expert}")

    widths = codecs.periodic_k_seq(rate)
    quarter_bits = 4 * sum(widths) // len(widths)
    code_words = DIM * INTER * quarter_bits // 128
    record_words = record_bytes // 4
    src = record_words
    dst = src + INTER
    table_offset = dst + INTER
    upload(device, 0, raw)
    upload(device, table_offset, table.numpy().astype("<f2", copy=False).tobytes())

    record = torch.frombuffer(raw, dtype=torch.uint8).reshape(1, record_bytes)
    matrices = codecs.decode_batch(record, DIM, INTER, rate, table=table.float())
    errors = []
    for step, (matrix, vector, rotated_vector) in enumerate(zip(matrices, inputs, rotated, strict=True)):
        expected = (matrix[0] @ vector).numpy().astype(np.float64)
        # Match the shader's interface, using upstream RHT on the input.
        upload(device, src, rotated_vector)
        device.run("engine_expert", matrix.shape[1], 1, 0, src, dst, step,
                   record_words, code_words, quarter_bits, table_offset)
        actual = device.read(dst, matrix.shape[1]).astype(np.float64)
        norm = np.linalg.norm(expected)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(f"{bank}: invalid CPU oracle for W{step + 1}")
        error = float(np.linalg.norm(actual - expected) / norm)
        errors.append(error if np.isfinite(error) else float("inf"))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", help="Comma-separated layer IDs. Default checks all 28.")
    parser.add_argument("--upstream", type=Path, default=Path(tempfile.gettempdir()) / "lamq-audit")
    parser.add_argument("--gpu", default="AMD Radeon RX 9070 XT")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    pinned = ROOT / "refs" / "hf-pinned"
    manifest = json.loads((pinned / "manifest.json").read_text(encoding="utf-8"))
    entries = {int(layer): entry for layer, entry in manifest["layers"].items()}
    if len(entries) != 28:
        raise ValueError("Expected 28 layers in the pinned manifest")
    try:
        layers = sorted({int(layer) for layer in args.layers.split(",")}) if args.layers else sorted(entries)
    except ValueError:
        parser.error("--layers must contain comma-separated integers")
    if set(layers) - entries.keys():
        parser.error(f"RTR layers available in the manifest: {sorted(entries)}")

    banks = {}
    for layer in layers:
        name = f"experts_layer_{layer:02}.bin"
        path = ROOT / "data" / "rtr28" / name
        if layer in (5, 7) and not path.is_file():
            path = ROOT / "data" / f"l{layer}" / name
        if not path.is_file():
            parser.error(f"Missing expert bank: {path}")
        banks[layer] = path

    codecs = verified_codecs(args.upstream)
    torch.set_num_threads(4)
    codebooks = pinned / "codebooks.pt"
    verify_file(codebooks, manifest["files"][codebooks.name])
    tables = torch.load(codebooks, map_location="cpu", weights_only=True)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    inputs = [torch.randn(dim, generator=generator, dtype=torch.float32) for dim in (DIM, INTER)]
    rotated = [codecs.rotate(vector.unsqueeze(0), seed=0).numpy().tobytes() for vector in inputs]

    # Device addresses are uint32 words. The 4096-entry FP16 table occupies 2048 words.
    capacity = max(entries[layer]["record_bytes"] for layer in layers) + (2 * INTER + 2048) * 4
    device = Device([capacity], args.gpu, args.debug)
    errors = []
    try:
        for layer in layers:
            bank = banks[layer]
            entry = entries[layer]
            expected_file = manifest["files"][bank.name]
            if expected_file["bytes"] != entry["record_bytes"] * EXPERTS:
                raise ValueError(f"{bank}: inconsistent manifest size")
            verify_file(bank, expected_file)
            table = tables[entry["rate"]]
            if table.dtype != torch.float16 or table.shape != (4096,):
                raise ValueError(f"Unexpected codebook layout for {entry['rate']}")
            expert = (SEED + layer) % EXPERTS
            w1, w2 = compare(device, codecs, bank, entry, expert, inputs, rotated, table)
            errors.extend((w1, w2))
            print(f"layer {layer:02} {entry['rate']:7} expert {expert:3} W1 {w1:.6e} W2 {w2:.6e}", flush=True)
    finally:
        device.close()
    maximum = max(errors)
    print(f"{len(layers)}/28 layers, max relative L2 {maximum:.6e}, tolerance {TOLERANCE:.1e}")
    return int(maximum > TOLERANCE)


if __name__ == "__main__":
    sys.exit(main())
