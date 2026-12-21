"""M04 fixed-scale candidate generation, in gate/up/down order."""

from dataclasses import dataclass

import numpy as np


def viterbi_symbols(target, diagonal, scale, table):
    """CPU DP for trellis_viterbi.comp. FP64 costs, zero start, free end."""
    x = np.asarray_chkfinite(target, dtype=np.float64)
    d = np.asarray_chkfinite(diagonal, dtype=np.float64)
    lut = np.asarray_chkfinite(table, dtype=np.float64)
    if (x.ndim != 1 or not x.size or d.shape != x.shape or np.any(d < 0)
            or lut.shape != (4096,) or not np.isfinite(scale) or scale <= 0):
        raise ValueError("Invalid Viterbi arguments")
    # Keep one survivor per low ten bits. The two high bits do not
    # affect the next transition, and are sufficient for traceback.
    costs = np.full(1024, np.inf)
    costs[0] = 0.
    back = np.empty((len(x), 1024), dtype=np.uint8)
    values = lut * float(scale)
    for step, value in enumerate(x):
        candidate = np.repeat(costs, 4) + d[step] * (value - values)**2
        paths = candidate.reshape(4, 1024)
        back[step] = paths.argmin(axis=0)
        costs = paths.min(axis=0)
    if not np.isfinite(costs.min()):
        raise ValueError("Viterbi cost overflow")
    low = int(costs.argmin())
    symbols = np.empty(len(x), dtype=np.uint8)
    for step in reversed(range(len(x))):
        symbols[step] = low & 3
        low = (low >> 2) | (int(back[step, low]) << 8)
    return symbols


@dataclass(frozen=True)
class CandidateUnit:
    """Full BF16 CPU rows, H64 block indices, original payloads and search inputs."""

    rows: tuple
    blocks: tuple[int, int, int]
    original: np.ndarray
    diagonal: np.ndarray
    table: np.ndarray
    rank: int


def _scales(original):
    scales = original[:, :2].copy().view("<f2").ravel()
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Expected positive finite FP16 scales")
    return scales


@dataclass(frozen=True)
class CandidateBank:
    codes: np.ndarray
    errors: np.ndarray
    fallbacks: tuple[bool, bool, bool] = (False, False, False)
    removed_ranks: tuple[int, int, int] = (0, 0, 0)

    def __post_init__(self):
        if (self.codes.shape != (3, 4, 18) or self.codes.dtype != np.uint8
                or self.errors.shape != (3, 4, 64) or self.errors.dtype != np.float64
                or not np.isfinite(self.errors).all()
                or np.any(self.codes[:, :, :2] != self.codes[:, :1, :2])):
            raise ValueError("Invalid candidate bank")
        _scales(self.codes[:, 0])
        for field in ("codes", "errors"):
            a = getattr(self, field)
            frozen = np.frombuffer(a.tobytes(), a.dtype).reshape(a.shape)
            object.__setattr__(self, field, frozen)

    @property
    def unique_counts(self):
        return tuple(len(np.unique(block, axis=0)) for block in self.codes)

    def changed_weights(self, indices):
        """Count changed decoded coordinates in the H64 representation."""
        chosen = self.errors[np.arange(3), indices]
        return int(np.count_nonzero(chosen != self.errors[:, 0]))


def h64(row):
    """Apply the engine's signed shuffle to the entire row before slicing."""
    import torch
    from amd_q2 import rotate

    if (row.device.type != "cpu" or row.dtype != torch.bfloat16 or row.ndim != 1
            or not len(row) or len(row) % 64):
        raise ValueError("Expected a complete CPU BF16 row")
    return np.asarray_chkfinite(rotate(row.float()[None])[0].numpy(), dtype=np.float64)


def direction(error, g, mode, rank, rng):
    """Project out at most r identifiable directions and restore the original norm."""
    return _direction_and_rank(error, g, mode, rank, rng)[0]


def _direction_and_rank(error, g, mode, rank, rng):
    length = np.linalg.norm(error)
    if length <= 1e-12:
        return None, 0
    if mode == "direct" or rank == 0:
        return error, 0
    if mode == "random":
        if rank == 64:
            return None, 64
        basis, _ = np.linalg.qr(rng.standard_normal((64, rank)))
    elif mode == "projected":
        # Match transfer.py's numerical rank without squaring the condition number.
        _, s, vt = np.linalg.svd(g, full_matrices=False)
        tol = s[0] * max(g.shape) * np.finfo(float).eps
        count = min(rank, np.count_nonzero(s > tol))
        if count == 64:
            return None, 64
        basis = vt[:count].T
    else:
        raise ValueError("Unknown projection mode")
    v = error - basis @ (basis.T @ error)
    norm = np.linalg.norm(v)
    # Never amplify the roundoff of an exactly removed vector.
    floor = max(1e-12, len(error) * np.finfo(float).eps * length)
    return (None if norm <= floor else v * (length / norm)), basis.shape[1]


def _encode(targets, d, scale, table, device):
    scales = np.full(3, scale, dtype="<f2")
    if device is not None:
        from qwen3_ldlq import viterbi
        return viterbi(device, targets, d, scales)
    paths = np.stack([viterbi_symbols(x, d, scale, table) for x in targets])
    packed = np.empty((3, 18), dtype="u1")
    packed[:, :2] = scales[:, None].view("u1")
    packed[:, 2:] = paths.reshape(3, 16, 4) @ np.array([1, 4, 16, 64], dtype="u1")
    return packed


def build_bank(unit, gradients, mode, seed, *, device=None, on_search=None):
    """Generate three proposals per original. Optional Vulkan device needs the same LUT."""
    import torch
    from .model import decode_blocks, reverse_pairs

    g = np.asarray_chkfinite(gradients, dtype=np.float64)
    d = np.asarray_chkfinite(unit.diagonal, dtype="<f4")
    table = np.asarray_chkfinite(unit.table, dtype="<f4")
    if (g.ndim != 2 or not len(g) or g.shape[1] != 192 or d.shape != (3, 64)
            or np.any(d < 0) or table.shape != (4096,) or len(unit.rows) != 3
            or len(unit.blocks) != 3 or unit.original.shape != (3, 18)
            or unit.original.dtype != np.uint8 or mode not in ("direct", "projected", "random")):
        raise ValueError("Invalid candidate inputs")
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
           or i < 0 for i in (*unit.blocks, unit.rank)) or unit.rank > 64:
        raise ValueError("Invalid block index or rank")
    if unit.blocks[0] != unit.blocks[1] or unit.rows[0].shape != unit.rows[1].shape:
        raise ValueError("Gate and up must use the same input block")
    scales = _scales(unit.original)
    weights = []
    for row, index in zip(unit.rows, unit.blocks):
        rotated = h64(row).reshape(-1, 64)
        if index >= len(rotated):
            raise ValueError("Block outside row")
        weights.append(rotated[index])
    weights = np.stack(weights)
    reverse = reverse_pairs("cpu")
    levels = torch.from_numpy(table.copy())

    def decode(payload):
        return decode_blocks(torch.from_numpy(payload.copy()), levels, reverse).numpy()

    errors = decode(unit.original) - weights
    codes = np.repeat(unit.original[:, None], 4, axis=1)
    fallbacks = []
    removed = []
    for i, child in enumerate(np.random.SeedSequence(seed).spawn(3)):
        block = g[:, i*64:(i+1)*64]
        # A zero metric keeps the original by tie-breaking at selection.
        v, count = _direction_and_rank(errors[i], block, mode, unit.rank, np.random.default_rng(child))
        removed.append(count)
        fallbacks.append(v is None)
        if v is not None:
            targets = weights[i] + np.array([-.5, .25, .5])[:, None] * v
            proposals = _encode(targets.astype("<f4"), d[i], scales[i], table, device)
            if on_search is not None:
                on_search(i, proposals.tobytes())
            codes[i, 1:] = proposals
        elif on_search is not None:
            on_search(i, None)
    decoded = decode(codes.reshape(-1, 18)).reshape(3, 4, 64)
    return CandidateBank(codes, decoded - weights[:, None], tuple(fallbacks), tuple(removed))
