"""Repack a frozen LDLQ expert bank for the experimental llama.cpp fork."""
import hashlib
import json
from pathlib import Path

import numpy as np
if __package__:
    from .vk_engine import BLOCKS
else:
    from vk_engine import BLOCKS

TABLE = "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"
SHAPES = ((4096, 768), (768, 4096))
GROUPS = 4096 * 768 // 64
MOE_BLOCKS = {layer: bid for bid, (layer, _, kind) in enumerate(BLOCKS) if kind == "E"}


def open_bank(folder: Path):
    meta = json.loads((folder / "manifest.json").read_bytes())
    table = (folder / "tables.bin").read_bytes()
    if (hashlib.sha256(table).hexdigest() != TABLE or meta["tables"] != TABLE
            or meta["format"] != "lab7-p7-v2" or meta["basis"]
            or meta["seeds"] != [[0, 0]] * 512 or meta["count"] != 512
            or meta["shapes"] != [list(s) for s in SHAPES]):
        raise ValueError("Incompatible Trellis2 bank")
    path = folder / "experts.bin"
    if path.stat().st_size != 512 * 2 * GROUPS * 18:
        raise ValueError("Wrong bank size")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["bank"]:
            raise ValueError("Bank checksum mismatch")
    return np.memmap(path, dtype="u1", mode="r", shape=(512, 2, GROUPS * 18))


def pack_matrix(blob, shape):
    """Interleave each FP16 scale with its 16 code bytes, without requantizing."""
    rows, cols = shape
    data = np.frombuffer(blob, dtype="u1")
    blocks = np.empty((rows * cols // 64, 18), dtype="u1")
    blocks[:, :2] = data[16 * len(blocks):].reshape(-1, 2)
    blocks[:, 2:] = data[:16 * len(blocks)].reshape(-1, 16)
    scales = blocks[:, :2].view("<f2")
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Invalid scale")
    return blocks.reshape(rows, cols // 64 * 18)


def add_experts(writer, layer, bank, experts=range(512)):
    """Map the checkpoint layer to a NemoChonk block. Use subsets only for tests."""
    import gguf
    bid = MOE_BLOCKS[layer]
    if writer.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("Only little-endian GGUF supported")
    for step, name in enumerate(("up", "down")):
        rows, cols = SHAPES[step]
        data = np.empty((len(experts), rows, cols // 64 * 18), dtype="u1")
        for i, expert in enumerate(experts):
            data[i] = pack_matrix(bank[expert, step], (rows, cols))
        writer.add_tensor(f"blk.{bid}.ffn_{name}_exps.weight", data,
                          raw_dtype=gguf.GGMLQuantizationType.TRELLIS2)
