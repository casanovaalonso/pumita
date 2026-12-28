"""Frozen independent CPU decoder from the pre-extraction H64 parity tools.

The circular decoder comes from experiments/trellis_hip/qwen_moment_parity.py
at ca0e69c, and the inverse basis from qwen_bf16_expert_error.py at the same
revision. This test oracle intentionally does not import the product package.
"""

import numpy as np

WALSH = np.array([[(-1.0) ** ((i & j).bit_count()) / 8 for j in range(64)] for i in range(64)])


def circular(blocks, table):
    scale_bits = blocks[:, 0].astype("<u2") | (blocks[:, 1].astype("<u2") << 8)
    if np.any((scale_bits == 0) | (scale_bits >= 0x7C00)):
        raise ValueError("Expected positive finite FP16 scales")
    pairs = ((blocks[:, 2:, None] >> np.array([0, 2, 4, 6], "u1")) & 3).reshape(-1, 64)
    states = pairs.astype("<u2")
    for lag in range(1, 6):
        states |= np.roll(pairs, lag, axis=1).astype("<u2") << (2 * lag)
    return table[states] * scale_bits.view("<f2").astype("<f4")[:, None]


def decode(payload, shape, table):
    rotated = circular(payload.reshape(-1, 18), table)
    rows, cols = shape
    y = rotated.reshape(shape)
    k = np.arange(1, cols + 1, dtype="uint32")
    neg = ((k * 2654435761) ^ (k * k * 2246822519)) >> 31
    grouped = y.reshape(rows, -1, 64) @ WALSH
    return (grouped.transpose(0, 2, 1).reshape(rows, cols) * np.where(neg, -1.0, 1.0)).astype("f")
