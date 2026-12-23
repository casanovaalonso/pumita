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
    # Keep each butterfly lane contiguous across many independent H64s.
    # Limit scratch to one tile and reuse it across the six stages.
    groups = cols // 64
    step = max(1, (64 << 10) // cols)
    capacity = min(step, len(rows))
    work = np.empty((64, capacity, groups), dtype=rows.dtype)
    scratch = np.empty((32, capacity, groups), dtype=rows.dtype)
    result = np.empty(rows.shape, dtype=rows.dtype)
    for start in range(0, len(rows), step):
        tile = rows[start:start+step]
        n = len(tile)
        lanes = work[:, :n]
        np.multiply(tile.reshape(n, 64, groups).swapaxes(0, 1),
                    signs.reshape(64, 1, groups), out=lanes)
        for width in (1, 2, 4, 8, 16, 32):
            pairs = lanes.reshape(-1, 2, width, n, groups)
            left, right = pairs[:, 0], pairs[:, 1]
            saved = scratch[:, :n].reshape(left.shape)
            np.copyto(saved, left)
            np.add(left, right, out=left)
            np.subtract(saved, right, out=right)
        dest = result[start:start+n].reshape(n, groups, 64)
        np.multiply(lanes.transpose(1, 2, 0), 0.125, out=dest)
    return result


@dataclass(frozen=True)
class PreparedGram:
    lower: np.ndarray
    inverse: np.ndarray
    diagonal: np.ndarray


def _symmetric(gram):
    # Exact Grams are common. Compare each off-diagonal tile only once
    # and keep temporary arrays small. allclose uses the right operand
    # for its relative tolerance, so test both directions on mismatches.
    for i in range(0, len(gram), 128):
        a = gram[i:i+128, :i+128]
        b = gram[:i+128, i:i+128].T
        if not np.array_equal(a, b) and not (
                np.allclose(a, b, rtol=1e-5, atol=1e-12)
                and np.allclose(b, a, rtol=1e-5, atol=1e-12)):
            return False
    return True


def _checked_gram(gram, samples):
    gram = np.asarray(gram, dtype=np.float64)
    if (gram.ndim != 2 or not gram.shape[0] or gram.shape[0] % 64
            or gram.shape[0] != gram.shape[1] or not np.isfinite(gram).all()
            or not _symmetric(gram)):
        raise ValueError("Expected a finite symmetric 64-aligned Gram matrix")

    if samples is not None and (isinstance(samples, bool)
                                or not isinstance(samples, (int, np.integer)) or samples < 1):
        raise ValueError("Expected a positive number of calibration rows")
    ratio = 0.05 if samples is None else min(1.0, len(gram) / int(samples))
    return gram, ratio


def _ridge(diagonal, ratio):
    ridge = diagonal.mean() * ratio
    if ridge <= 0 or not np.isfinite(ridge):
        raise ValueError("Invalid calibration energy")
    return ridge


def prepare_gram(gram, *, samples=None):
    """Use the historical 5% ridge unless given an expert's routed row count.

    The experimental ridge scales with dimension / observations, capped at
    one mean diagonal. This assumes independent rows, not independent tokens.
    """
    gram, ratio = _checked_gram(gram, samples)
    transformed = _rotate(_rotate(gram).T).T
    ridge = _ridge(transformed.diagonal(), ratio)
    cols = len(gram)
    transformed.flat[::cols + 1] += ridge
    try:
        lower = np.linalg.cholesky(transformed)
    except np.linalg.LinAlgError as error:
        raise ValueError("Invalid calibration Gram after damping") from error
    del transformed
    return _pack_factor(lower)


def _pack_factor(lower):
    cols = len(lower)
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


def _feedback_table(table):
    # Packed symbols are oldest first in the low bits. Reverse the six
    # base-4 digits of each table index once, before the LDLQ loop.
    return table.reshape((4,) * 6).T.flatten()


_WINDOW_SHIFTS = np.arange(6, 22, 2, dtype=np.uint32)


def _decode_blocks(packed, feedback_table):
    # Each overlapping 32-bit word holds eight symbols and their history.
    # The first word overlaps the FP16 scale, so clear that history in a copy.
    words = np.lib.stride_tricks.sliding_window_view(packed.view("<u2"), 2, axis=1)
    windows = words.view("<u4").reshape(-1, 8).copy()
    windows[:, 0] &= 0xffff0000
    states = ((windows[:, :, None] >> _WINDOW_SHIFTS) & 4095).reshape(-1, 64)
    scale = packed[:, :2].view("<f2").astype(np.float32)
    return feedback_table[states] * scale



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


def _calibrated(device, rows, feedback_table, factor):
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
            error = block - _decode_blocks(encoded, feedback_table)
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
    if gram is not None:
        feedback_table = _feedback_table(table)
    step = max(1, min(65535, (_TILE_ELEMENTS if gram is None else 4 * _TILE_ELEMENTS) // cols))
    packed = np.empty((rows, cols // 64 * 18), dtype=np.uint8)
    for start in range(0, rows, step):
        tile = np.ascontiguousarray(weights[start:start+step])
        if not np.isfinite(tile).all():
            raise ValueError("Expected finite input weights")
        encoded = _plain(device, tile) if gram is None else _calibrated(device, tile, feedback_table, gram)
        packed[start:start+len(tile)] = encoded.reshape(len(tile), -1)
    return packed


def encode_resident(device, weights, table, gram):
    """Opt-in single-matrix LDLQ for nano_vulkan builds with ldlq_step.

    Use a prepared Gram and the standard 48 MiB arena. Reject matrices
    that do not fit before issuing any transfer. The host path remains the
    reference because CPU BLAS accumulation can differ across platforms.
    """
    from .device import BANK_BYTES

    rows, cols = weights.shape
    groups = cols // 64
    if not (0 < rows <= 65535 and 0 < cols <= 65536 and cols % 64 == 0):
        raise ValueError("Invalid LDLQ matrix dimensions")
    if not isinstance(gram, PreparedGram):
        raise TypeError("Expected a prepared Gram")
    target = 4096 + cols + cols*cols + 64*cols + 2*rows*cols
    output = target + rows*64
    if output + groups*rows*5 > BANK_BYTES//4:
        raise ValueError("Matrix exceeds the resident arena")
    arrays = (table, gram.diagonal, gram.lower, gram.inverse, weights)
    shapes = ((4096,), (groups,64), (cols,cols), (groups,64,64), (rows,cols))
    for a, shape in zip(arrays, shapes, strict=True):
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("Invalid resident input")
    staging = device.up
    pos = 0
    for a in (*arrays[:-1], _rotate(weights)):
        staging[pos:pos+a.nbytes] = memoryview(np.ascontiguousarray(a)).cast("B")
        pos += a.nbytes
    device.send(0, pos)
    for group in reversed(range(groups)):
        device.run("ldlq_step", rows, 1, rows, cols, group, 0)
        device.run("trellis_encode", (rows+63)//64, 1, target,
                   output+group*rows*5, 0, rows, 4096+64*group)
        if group:
            device.run("ldlq_step", rows, 1, rows, cols, group, 1)
    records = _read_blocks(device, output, rows*groups)
    return records.reshape(groups, rows, 18).transpose(1, 0, 2).reshape(rows, -1).copy()
