"""Stream raw Qwen4 Q4_K experts using only the serial CPU ggml-base encoder."""
from collections.abc import Iterator
import ctypes as ct
from pathlib import Path

import numpy as np

if __package__:
    from . import qwen_bf16_shards as shards
else:
    import qwen_bf16_shards as shards


Q4_K = 12
BLOCK, BLOCK_BYTES = 256, 144
MATRIX_BYTES = shards.MID * shards.WIDTH // BLOCK * BLOCK_BYTES
EXPERT_BYTES = 3 * MATRIX_BYTES


class Q4K:
    def __init__(self, dll: Path):
        lib = ct.CDLL(str(dll.resolve()))
        for fn, result, want in (
            (lib.ggml_type_name, ct.c_char_p, b"q4_K"),
            (lib.ggml_blck_size, ct.c_int64, BLOCK),
            (lib.ggml_type_size, ct.c_size_t, BLOCK_BYTES),
            (lib.ggml_quantize_requires_imatrix, ct.c_bool, False),
        ):
            fn.argtypes = [ct.c_int]
            fn.restype = result
            if fn(Q4_K) != want:
                raise ValueError(f"{dll}: incompatible ggml Q4_K type or imatrix requirement")
        self._quantize = lib.ggml_quantize_chunk
        self._quantize.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64,
                                   ct.c_int64, ct.c_int64, ct.c_void_p]
        self._quantize.restype = ct.c_size_t
        self._dequantize = lib.dequantize_row_q4_K
        self._dequantize.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
        self._dequantize.restype = None

    def dequantize(self, blob: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode one complete expert in the original HF projection shapes."""
        raw = np.frombuffer(blob, dtype=np.uint8)
        if raw.size != EXPERT_BYTES:
            raise ValueError(f"Expected {EXPERT_BYTES} bytes per Q4_K expert")
        mid, width = shards.MID, shards.WIDTH
        decoded = np.empty((3, mid * width), dtype=np.float32)
        self._dequantize(raw.ctypes.data, decoded.ctypes.data, decoded.size)
        if not np.isfinite(decoded).all():
            raise ValueError("Nonfinite Q4_K values")
        gate, up, down = decoded
        return gate.reshape(mid, width), up.reshape(mid, width), down.reshape(width, mid)

    def encode_expert(self, gu: np.ndarray, down: np.ndarray) -> bytes:
        """Encode one raw BF16 gate/up pair and down projection."""
        return self._encode(gu, down, np.empty(shards.MID * shards.WIDTH, np.float32),
                            np.empty((3, MATRIX_BYTES), np.uint8))

    def _encode(self, gu, down, scratch, packed):
        mid, width = shards.MID, shards.WIDTH
        if (gu.shape != (2 * mid, width) or down.shape != (width, mid)
                or gu.dtype != np.dtype("<u2") or down.dtype != np.dtype("<u2")
                or mid % BLOCK or width % BLOCK or mid * width // BLOCK * BLOCK_BYTES != MATRIX_BYTES):
            raise ValueError("Invalid BF16 expert geometry for Q4_K")
        for dest, matrix in zip(packed, (gu[:mid], gu[mid:], down), strict=True):
            bits = scratch.view(np.uint32).reshape(matrix.shape)
            np.left_shift(matrix, 16, dtype=np.uint32, out=bits)
            if not np.isfinite(scratch).all():
                raise ValueError("Nonfinite BF16 expert weights")
            written = self._quantize(Q4_K, scratch.ctypes.data, dest.ctypes.data,
                                     0, *matrix.shape, None)
            if written != MATRIX_BYTES:
                raise RuntimeError(f"Q4_K wrote {written} bytes, expected {MATRIX_BYTES}")
        return packed.tobytes()

    def chunks(self, root: Path, inv: dict, layer: int) -> Iterator[bytes]:
        """Yield one gate | up | down payload per expert from a checked inventory."""
        gu, down, _ = shards.layer_weights(root, inv, layer)
        n, mid, width = shards.EXPERTS, shards.MID, shards.WIDTH
        if gu.shape != (n, 2 * mid, width) or down.shape != (n, width, mid):
            raise ValueError("Invalid BF16 expert geometry for Q4_K")

        # Widen one matrix at a time into contiguous native FP32 storage.
        scratch = np.empty(mid * width, dtype=np.float32)
        packed = np.empty((3, MATRIX_BYTES), dtype=np.uint8)
        for expert in range(n):
            try:
                blob = self._encode(gu[expert], down[expert], scratch, packed)
            except ValueError as exc:
                raise ValueError(f"Layer {layer}, expert {expert}: {exc}") from exc
            yield blob
