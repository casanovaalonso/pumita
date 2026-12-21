"""Read the M05 pilot rows from verified BF16 and FisherPilot GGUF mappings."""
import numpy as np
import torch

from .model import Model, TYPE, PROJS, ffn_key
from .recipe import development_recipe
from .units import WIDTH, INTERMEDIATE, LAYERS
from evaluation.manifest import file_digest


def open_models(teacher, parent):
    """Check both complete inputs before mapping either one on the CPU."""
    ref = development_recipe()["local_reference"]
    if file_digest(teacher) != ref["bf16_sha256"] or file_digest(parent) != ref["control_sha256"]:
        raise ValueError("Unregistered BF16 or FisherPilot file")
    return Model(teacher, device="cpu"), Model(parent, device="cpu")


def search_diagonal(g):
    """Common per-coordinate weights for the four Viterbi banks, G already / sqrt(N).

    Scaling a complete objective by a positive constant preserves the minimizing
    path. Use one exact power of two per block before the FP32 search interface.
    The selector still uses the original, unscaled FP64 metric.
    """
    g = np.asarray_chkfinite(g, dtype=np.float64)
    if g.ndim != 2 or not len(g) or g.shape[1] != 192:
        raise ValueError("Expected N by 192 normalized rows")
    with np.errstate(over="raise", invalid="raise", under="raise"):
        d = np.square(g).sum(axis=0).reshape(3, 64)
        _, exponent = np.frexp(d.max(axis=1, keepdims=True))
        scaled = np.ldexp(d, -exponent).astype("<f4")
    if np.any((d > 0) & (scaled < np.finfo(np.float32).tiny)):
        raise FloatingPointError("A positive Viterbi weight may be flushed to zero")
    return scaled


def extract(teacher, parent, unit, g, table, rank):
    """Extract whole input rows before H64, and only the paired A0 codes."""
    from .candidates import CandidateUnit
    if (unit.layer not in LAYERS or unit.gate != unit.up
            or unit.down.block != unit.gate.row % (INTERMEDIATE // 64)):
        raise ValueError("Mismatched pilot blocks")
    rows, blocks, original = [], [], []
    for p in PROJS:
        key = ffn_key(unit.layer, p)
        w, h = (INTERMEDIATE, WIDTH) if p == "down" else (WIDTH, INTERMEDIATE)
        block = getattr(unit, p)
        t, q = teacher[key], parent[key]
        if (t.tensor_type != TYPE.BF16 or q.tensor_type != TYPE.TRELLIS2
                or t.data.dtype != np.uint8 or q.data.dtype != np.uint8
                or t.data.shape != (h, w*2) or q.data.shape != (h, w//64*18)
                or not 0 <= block.row < h or not 0 <= block.block < w//64):
            raise ValueError(f"Unexpected pilot tensor or block: {key}")
        rows.append(torch.from_numpy(t.data[block.row].copy()).view(torch.bfloat16))
        blocks.append(block.block)
        start = 18 * block.block
        original.append(q.data[block.row, start:start+18])
    return CandidateUnit(tuple(rows), tuple(blocks), np.stack(original),
                         search_diagonal(g), table, rank)
