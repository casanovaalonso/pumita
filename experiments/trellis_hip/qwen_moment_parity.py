"""CPU diagnostics for Qwen input/hidden moments and circular H64 banks.

Changed blocks use the pinned codebook and a circular NumPy decoder.
No HIP library or device is needed.
"""
import math

import numpy as np

from qwen_bf16_encode import SIZE

_CHUNK_BLOCKS = 8192


def _validate_pair(a, b, dtype):
    if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
            and a.shape == b.shape and a.ndim == 3 and a.size
            and a.dtype == b.dtype == dtype):
        raise ValueError(f"Expected matching nonempty 3D {np.dtype(dtype)} arrays")


def _energy(a):
    return float(np.einsum("ij,ij->", a, a, dtype=np.float64))


def _relative(delta_sq, ref_sq):
    if delta_sq == 0:
        return 0.0
    return math.sqrt(delta_sq / ref_sq) if ref_sq else None


def _asymmetry(a):
    return float(np.abs(np.subtract(a, a.T, dtype=np.float64)).max())


def compare_grams(reference, candidate):
    """Bitwise exactness and FP64 errors by expert and across the full batch.

    Relative error is zero for equal zero matrices and null for a nonzero
    difference against zero. Asymmetry measures max(abs(G - G.T)).
    """
    _validate_pair(reference, candidate, np.float32)
    if reference.shape[1] != reference.shape[2]:
        raise ValueError("Expected square Gram matrices")

    experts = []
    ref_sq = delta_sq = 0.0
    for i, (a, b) in enumerate(zip(reference, candidate)):
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Nonfinite Gram for expert {i}")
        diff = np.subtract(a, b, dtype=np.float64)
        norm, error = _energy(a), _energy(diff)
        ref_sq += norm
        delta_sq += error
        experts.append(dict(exact=np.array_equal(a.view("u4"), b.view("u4")),
                            relative_frobenius=_relative(error, norm),
                            max_abs=float(np.abs(diff).max()),
                            reference_max_asymmetry=_asymmetry(a),
                            candidate_max_asymmetry=_asymmetry(b)))
    maxima = {key: max(row[key] for row in experts)
              for key in ("max_abs", "reference_max_asymmetry", "candidate_max_asymmetry")}
    return dict(exact=all(row["exact"] for row in experts), per_expert=experts,
                relative_frobenius=_relative(delta_sq, ref_sq), **maxima)


def _levels():
    from qwen_h64 import load_levels
    return load_levels()


def _circular(blocks, table):
    scale_bits = blocks[:, 0].astype("<u2") | (blocks[:, 1].astype("<u2") << 8)
    if np.any((scale_bits == 0) | (scale_bits >= 0x7c00)):
        raise ValueError("Expected positive finite FP16 scales")
    # Four two-bit symbols per byte, least significant pair first.
    pairs = ((blocks[:, 2:, None] >> np.array([0, 2, 4, 6], "u1")) & 3).reshape(-1, 64)
    states = pairs.astype("<u2")
    for lag in range(1, 6):
        states |= np.roll(pairs, lag, axis=1).astype("<u2") << (2 * lag)
    return table[states] * scale_bits.view("<f2").astype("<f4")[:, None]


def compare_packed(reference, candidate):
    """Compare [experts, 3, SIZE] banks. Scale and code counts can overlap.

    Relative L2 uses only changed blocks for both numerator and denominator.
    The inverse H64 transform is orthogonal, so the ratio is unchanged by
    the inverse (apart from rounding). No full bank is unpacked.
    """
    _validate_pair(reference, candidate, np.uint8)
    if reference.shape[1:] != (3, SIZE):
        raise ValueError("Wrong bank geometry")

    experts = blocks = scales = codes = byte_count = 0
    ref_sq = delta_sq = 0.0
    table = None
    for left, right in zip(reference, candidate):
        before = blocks
        for start in range(0, left.size // 18, _CHUNK_BLOCKS):
            part = slice(start, start + _CHUNK_BLOCKS)
            a, b = left.reshape(-1, 18)[part], right.reshape(-1, 18)[part]
            for data in (a, b):
                bits = data[:, :2].copy().view("<u2")
                if bits.min() == 0 or bits.max() > 0x68d5:  # Same limit as check_bank.
                    raise ValueError("Invalid FP16 scale")
            changed = a != b
            byte_count += int(np.count_nonzero(changed))
            mask = changed.any(axis=1)
            if not mask.any():
                continue
            blocks += int(np.count_nonzero(mask))
            scales += int(np.count_nonzero(changed[:, :2].any(axis=1)))
            codes += int(np.count_nonzero(changed[:, 2:].any(axis=1)))
            if table is None:
                table = _levels()
            x, y = _circular(a[mask], table), _circular(b[mask], table)
            ref_sq += _energy(x)
            delta_sq += _energy(np.subtract(x, y, dtype=np.float64))
        experts += blocks != before
    return dict(exact=blocks == 0, differing_experts=experts, differing_blocks=blocks,
                differing_scale_blocks=scales, differing_code_blocks=codes,
                differing_bytes=byte_count, changed_blocks_relative_l2=_relative(delta_sq, ref_sq))
