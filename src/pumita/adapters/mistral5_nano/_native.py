"""Strict local safetensors transport reader and NumPy MXFP4 dequantizer."""

import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np


def stamp(path: Path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def header(path: Path, expected):
    """Validate complete file geometry while reading only the JSON header."""
    before = stamp(path)
    if before[2] != expected[0]:
        raise ValueError(f"{path.name}: wrong shard size")
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= min(16_000_000, before[2] - 8):
            raise ValueError(f"{path.name}: invalid safetensors header length")
        raw = stream.read(size)
    if sha256(raw).hexdigest() != expected[2]:
        raise ValueError(f"{path.name}: safetensors header SHA256 mismatch")

    # Use the same duplicate-key guard as receipts and other adapters.
    def unique(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError("Duplicate safetensors JSON key")
        return value

    descriptors = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(descriptors, dict):
        raise ValueError("Expected a safetensors JSON object")
    descriptors.pop("__metadata__", None)
    result, end = {}, 0
    try:
        ordered = sorted(descriptors.items(), key=lambda item: item[1]["data_offsets"])
        for key, desc in ordered:
            begin, stop = desc["data_offsets"]
            shape = desc["shape"]
            width = {"BF16": 2, "F32": 4, "U8": 1}.get(desc["dtype"])
            if (
                not width
                or not isinstance(shape, list)
                or not all(type(n) is int and n >= 0 for n in shape)
                or type(begin) is not int
                or type(stop) is not int
                or begin != end
                or stop - begin != math.prod(shape) * width
            ):
                raise ValueError(f"{path.name}: invalid tensor geometry for {key}")
            result[key] = dict(file=path.name, offset=8 + size + begin, shape=shape, dtype=desc["dtype"])
            end = stop
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path.name}: invalid safetensors tensor descriptor") from exc
    if not result or end + size + 8 != before[2]:
        raise ValueError(f"{path.name}: inconsistent safetensors payload length")
    if stamp(path) != before:
        raise ValueError(f"{path.name}: changed during header validation")
    return result, end


def dequantize_mxfp4(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Decode linear E2M1 nibbles with one UE8M0 exponent per 32 K values.

    Even K elements occupy the low nibble. A scale byte e means 2**(e-127),
    with 255 reserved for NaN. No zero-point or additional global scale exists.
    """
    packed, scales = np.asarray(packed), np.asarray(scales)
    if (
        packed.dtype != np.uint8
        or packed.ndim != 2
        or not all(packed.shape)
        or packed.shape[1] % 16
        or scales.dtype != np.uint8
        or scales.shape != (packed.shape[0], packed.shape[1] // 16)
    ):
        raise ValueError("Invalid MXFP4 packed weight or group-32 scale geometry")
    if (scales == 255).any():
        raise ValueError("MXFP4 UE8M0 scale contains reserved NaN")
    table = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    values = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.float32)
    values[:, ::2] = table[packed & 15]
    values[:, 1::2] = table[packed >> 4]
    exponents = np.repeat(scales.astype(np.int16) - 127, 32, axis=1)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        np.ldexp(values, exponents, out=values)
    if not np.isfinite(values).all():
        raise ValueError("MXFP4 dequantization exceeds finite float32 range")
    return values
