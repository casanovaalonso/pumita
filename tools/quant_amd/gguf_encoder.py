"""Vulkan Trellis2 packing for GGUF matrices, with optional block LDLQ."""

from dataclasses import dataclass

import numpy as np


_TABLE_WORDS = 4096
_TILE_ELEMENTS = 4 << 20
_PANEL_COLUMNS = 8 * 64


def _rotate(rows):
    """Apply the reader's signed, interleaved H64 basis change to each row."""
    cols = rows.shape[-1]
    index = np.arange(1, cols + 1, dtype=np.uint32)
    sign_bit = ((index * 2654435761) ^ (index * index * 2246822519)) >> 31
    signs = (1 - 2 * sign_bit.astype(np.int8)).astype(rows.dtype)
    values = (rows * signs).reshape(-1, 64, cols // 64).transpose(0, 2, 1).copy()
    for width in (1, 2, 4, 8, 16, 32):
        pairs = values.reshape(-1, 2, width)
        left = pairs[:, 0].copy()
        pairs[:, 0] = left + pairs[:, 1]
        pairs[:, 1] = left - pairs[:, 1]
    values *= 0.125
    return values.reshape(rows.shape)


@dataclass(frozen=True)
class PreparedGram:
    lower: np.ndarray
    inverse: np.ndarray
    diagonal: np.ndarray


def prepare_gram(gram):
    """Factor an original-basis Gram once for reuse across routed experts."""
    gram = np.asarray(gram, dtype=np.float64)
    if (gram.ndim != 2 or not gram.shape[0] or gram.shape[0] % 64
            or gram.shape[0] != gram.shape[1] or not np.isfinite(gram).all()
            or not np.allclose(gram, gram.T, rtol=1e-5, atol=1e-12)):
        raise ValueError("Expected a finite symmetric 64-aligned Gram matrix")

    # Transform both axes, then add the same 5% ridge as qwen3_ldlq.
    transformed = _rotate(_rotate(gram).T).T
    ridge = transformed.diagonal().mean() * 0.05
    if ridge <= 0 or not np.isfinite(ridge):
        raise ValueError("Invalid calibration energy")
    cols = len(gram)
    transformed.flat[::cols + 1] += ridge
    try:
        lower = np.linalg.cholesky(transformed)
    except np.linalg.LinAlgError as error:
        raise ValueError("Invalid calibration Gram after damping") from error
    del transformed
    groups = cols // 64
    indices = np.arange(groups)
    blocks = lower.reshape(groups, 64, groups, 64)[indices, :, indices, :]
    diagonal = np.square(blocks).sum(axis=-1)
    diagonal /= diagonal.mean(axis=-1, keepdims=True)
    return PreparedGram(lower.astype(np.float32), np.linalg.inv(blocks).astype(np.float32),
                        diagonal.astype("<f4"))


def _read_blocks(device, offset, count):
    raw = device.read(offset, 5 * count, "<u4").view(np.uint8).reshape(count, 20)
    packed = np.empty((count, 18), dtype=np.uint8)
    scales = raw[:, :2].copy().view("<u2")
    if np.any(scales >= 0x7c00):
        raise ValueError("Trellis2 scale exceeds the finite positive FP16 range")
    # The beam may emit zero when the input has zero energy or the fitted scale
    # rounds down. GGUF requires a positive scale even for zero-valued blocks.
    scales[scales == 0] = 1
    packed[:, :2] = scales.view(np.uint8)
    packed[:, 2:] = raw[:, 4:]
    return packed


def _decode_blocks(packed, table):
    shifts = np.arange(0, 8, 2, dtype=np.uint8)
    codes = ((packed[:, 2:, None] >> shifts) & 3).reshape(-1, 64).astype(np.uint16)
    for lag in (1, 2, 4):
        codes[:, lag:] |= codes[:, :-lag] << (2 * lag)
        codes &= 4095
    scale = packed[:, :2].copy().view("<f2").astype(np.float32)
    return table[codes] * scale


def _plain(device, rows):
    count = rows.size // 64
    offset = _TABLE_WORDS
    rotated_offset = offset + rows.size
    device.up[:rows.nbytes] = memoryview(rows).cast("B")
    device.send(offset, rows.nbytes)
    device.run("engine_h64", rows.shape[1] // 64, len(rows), offset, rotated_offset, rows.shape[1])
    device.run("trellis_encode", (count + 63) // 64, 1, rotated_offset, offset, 0, count, 0)
    return _read_blocks(device, offset, count)


def _project(device, target, diagonal):
    target = np.ascontiguousarray(target, dtype="<f4")
    diagonal_bytes = diagonal.nbytes
    upload = device.up
    upload[:diagonal_bytes] = memoryview(diagonal).cast("B")
    upload[diagonal_bytes:diagonal_bytes + target.nbytes] = memoryview(target).cast("B")
    device.send(_TABLE_WORDS, diagonal_bytes + target.nbytes)
    start = _TABLE_WORDS + 64
    output = start + target.size
    device.run("trellis_encode", (len(target) + 63) // 64, 1,
               start, output, 0, len(target), _TABLE_WORDS)
    return _read_blocks(device, output, len(target))


def _calibrated(device, rows, table, factor):
    weights = _rotate(rows)
    errors = np.empty_like(weights)
    cols = weights.shape[1]
    packed = np.empty((len(rows), cols // 64, 18), dtype=np.uint8)
    for start in reversed(range(0, cols, _PANEL_COLUMNS)):
        end = min(start + _PANEL_COLUMNS, cols)
        # One GEMM supplies the contributions of all later panels. Inside this
        # panel, accumulate each newly decoded block's contribution immediately.
        feedback = errors[:, end:] @ factor.lower[end:, start:end]
        for lo in range(end - 64, start - 1, -64):
            hi = lo + 64
            group = lo // 64
            block = weights[:, lo:hi]
            target = block + feedback[:, lo-start:hi-start] @ factor.inverse[group]
            encoded = _project(device, target, factor.diagonal[group])
            packed[:, group] = encoded
            error = block - _decode_blocks(encoded, table)
            errors[:, lo:hi] = error
            if lo > start:
                feedback[:, :lo-start] += error @ factor.lower[lo:hi, start:lo]
    return packed


def encode(device, weights, table, gram=None):
    """Pack FP32 rows to contiguous uint8 GGUF blocks using a 48 MiB Vulkan arena.

    Supply the raw original-basis input second moment or a PreparedGram for
    LDLQ. With no Gram, dispatch the independent beam encoder for every block.
    """
    weights = np.asarray(weights)
    if (weights.ndim != 2 or 0 in weights.shape or weights.shape[1] % 64
            or weights.dtype != np.dtype("<f4")):
        raise ValueError("Expected nonempty FP32 rows with columns divisible by 64")
    rows, cols = weights.shape
    if cols > _TILE_ELEMENTS:
        raise ValueError("Trellis2 row exceeds the Vulkan workspace")
    table = np.ascontiguousarray(table, dtype="<f4")
    if table.shape != (_TABLE_WORDS,) or not np.isfinite(table).all():
        raise ValueError("Expected 4096 finite Trellis2 levels")
    if gram is not None:
        if not isinstance(gram, PreparedGram):
            if np.shape(gram) != (cols, cols):
                raise ValueError("Calibration Gram does not match the input width")
            gram = prepare_gram(gram)
        if gram.lower.shape != (cols, cols):
            raise ValueError("Calibration Gram does not match the input width")

    device.up[:table.nbytes] = memoryview(table).cast("B")
    device.send(0, table.nbytes)
    step = max(1, min(65535, (_TILE_ELEMENTS if gram is None else 4 * _TILE_ELEMENTS) // cols))
    packed = np.empty((rows, cols // 64 * 18), dtype=np.uint8)
    for start in range(0, rows, step):
        tile = np.ascontiguousarray(weights[start:start+step])
        if not np.isfinite(tile).all():
            raise ValueError("Expected finite input weights")
        encoded = _plain(device, tile) if gram is None else _calibrated(device, tile, table, gram)
        packed[start:start+len(tile)] = encoded.reshape(len(tile), -1)
    return packed
