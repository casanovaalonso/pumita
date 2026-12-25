"""CPU references for the raw circular H64 and signed Q4 block formats."""

from pathlib import Path

import numpy as np


def matrix_bytes(rows: int, cols: int, codec: str) -> int:
    if type(rows) is not int or type(cols) is not int or rows < 1 or cols < 1 or cols % 64:
        raise ValueError("Expected positive matrix dimensions with columns divisible by 64")
    if codec not in ("h64", "q4"):
        raise ValueError("Unknown codec: expected 'h64' or 'q4'")
    return rows * (cols // 64) * (18 if codec == "h64" else 34)


def load_levels(path: Path) -> np.ndarray:
    data = Path(path).read_bytes()
    if len(data) != 4096 * 4:
        raise ValueError("Expected a 4096-entry little-endian FP32 level table")
    table = np.frombuffer(data, dtype="<f4")
    if not np.isfinite(table).all():
        raise ValueError("Expected finite Trellis levels")
    return table


def circular_blocks(blocks, table):
    """Decode the six circular two-bit symbols forming each 12-bit state."""
    scale_bits = blocks[:, 0].astype("<u2") | (blocks[:, 1].astype("<u2") << 8)
    if np.any((scale_bits == 0) | (scale_bits >= 0x7C00)):
        raise ValueError("Expected positive finite FP16 scales")
    pairs = ((blocks[:, 2:, None] >> np.array([0, 2, 4, 6], "u1")) & 3).reshape(-1, 64)
    states = pairs.astype("<u2")
    for lag in range(1, 6):
        states |= np.roll(pairs, lag, axis=1).astype("<u2") << (2 * lag)
    return table[states] * scale_bits.view("<f2").astype("<f4")[:, None]


_WALSH = np.array([[(-1.0) ** ((i & j).bit_count()) / 8 for j in range(64)] for i in range(64)])


def inverse_h64(y):
    """Undo the signed, interleaved basis in FP64, then round to FP32."""
    rows, cols = y.shape
    k = np.arange(1, cols + 1, dtype="uint32")
    neg = ((k * 2654435761) ^ (k * k * 2246822519)) >> 31
    grouped = y.reshape(rows, -1, 64) @ _WALSH
    return (grouped.transpose(0, 2, 1).reshape(rows, cols) * np.where(neg, -1.0, 1.0)).astype("f")


def pack_q4_reference(x):
    """64 unrotated weights: FP16 positive scale and 32 signed-nibble bytes."""
    a = np.asarray(x, dtype="<f4").reshape(-1, 64)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite input")
    scales = np.maximum(-a.min(1) / 8, a.max(1) / 7)
    with np.errstate(over="ignore"):
        scales = np.where((a == 0).all(axis=1), 1, np.maximum(scales, 2.0**-24)).astype("<f2")
    if not np.isfinite(scales).all():
        raise ValueError("Unrepresentable scale")
    q = np.clip(np.rint(a / scales.astype("f")[:, None]), -8, 7).astype("i") + 8
    out = np.empty((len(a), 34), "u1")
    out[:, :2] = scales.view("u1").reshape(-1, 2)
    out[:, 2:] = q[:, ::2] | (q[:, 1::2] << 4)
    return out


def unpack_q4(blocks):
    if blocks.dtype != np.uint8 or blocks.ndim != 2 or blocks.shape[1] != 34:
        raise ValueError("Invalid Q4 geometry")
    scales = blocks[:, :2].copy().view("<f2").astype("f")
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Bad Q4 scale")
    q = np.empty((len(blocks), 64), "f")
    q[:, ::2] = blocks[:, 2:] & 15
    q[:, 1::2] = blocks[:, 2:] >> 4
    return (q - 8) * scales


def decode_matrix(data: bytes, rows: int, cols: int, codec: str, table: Path) -> np.ndarray:
    """Decode raw matrix bytes; no model-specific metadata or Q4 header."""
    expected = matrix_bytes(rows, cols, codec)
    if not isinstance(data, bytes) or len(data) != expected:
        raise ValueError(f"Expected exactly {expected} raw matrix bytes")
    if codec == "q4":
        return unpack_q4(np.frombuffer(data, "u1").reshape(-1, 34)).reshape(rows, cols)
    levels = load_levels(table)
    out = np.empty((rows, cols), dtype="f")
    # Bound temporary state and FP64 transform buffers for large expert matrices.
    row_bytes = cols // 64 * 18
    chunk_rows = max(1, 8192 // (cols // 64))
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        blocks = np.frombuffer(
            data, "u1", count=(stop - start) * row_bytes, offset=start * row_bytes
        ).reshape(-1, 18)
        out[start:stop] = inverse_h64(circular_blocks(blocks, levels).reshape(stop - start, cols))
    return out
