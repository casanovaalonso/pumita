"""Matrix facade over the device-bound LDLQ workspace and raw Q4 packer."""

import ctypes as ct
import os
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from threading import current_thread

import numpy as np

from ._codecs import codec_spec, matrix_bytes
from ._hip import HipEncoder
from ._reference import load_levels


def hip_pack_q4(library, *, max_blocks=16384):
    """Bind the existing Q4 export for bounded block batches."""
    codec = codec_spec("q4")
    fn = getattr(library, codec.pack_symbol)
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    fn.restype = ct.c_int

    def pack(x):
        a = np.ascontiguousarray(x, dtype=np.float32)
        if a.size % codec.block_weights or not 0 < a.size // codec.block_weights <= max_blocks:
            raise ValueError("Expected complete Q4 blocks within the batch limit")
        result = np.empty((a.size // codec.block_weights, codec.block_bytes), "u1")
        status = fn(a.ctypes.data, result.ctypes.data, len(result))
        if status == -2:
            raise ValueError("Nonfinite input or invalid FP16 scale")
        if status:
            raise RuntimeError(f"HIP pack failed with status {status}")
        return result

    return pack


class HipQuantizer:
    """Encode 2D matrices using circular H64 LDLQ or unrotated signed Q4.

    Gram is the unnormalized activation second moment X.T @ X. H64
    normalizes on device with adaptive ridge min(1, cols/count); zero count
    selects identity. Q4 ignores the validated Gram. DLLs are loaded lazily.
    """

    def __init__(self, encoder_dir: Path, table: Path):
        self.encoder_dir = Path(encoder_dir).resolve()
        self.table = Path(table)
        self._owner = current_thread()
        self._sessions = {}
        self._q4 = self._q4_lib = None
        self._closed = False

    @cached_property
    def _levels(self):
        # Keep the immutable bytes used by every session, even if the file changes.
        return load_levels(self.table)

    @property
    def table_sha256(self):
        return sha256(self._levels).hexdigest()

    def __enter__(self):
        self._check()
        return self

    def _check(self):
        if self._owner is not current_thread():
            raise RuntimeError("Use the HIP quantizer on its creating thread")
        if self._closed:
            raise RuntimeError("Closed HIP quantizer")

    def close(self):
        if self._closed:
            return
        self._check()
        for _, session, _ in self._sessions.values():
            session.close()
        self._sessions.clear()
        self._q4 = self._q4_lib = None
        self._closed = True

    def __exit__(self, *exc):
        self.close()

    def encode(self, weights, gram, count: int, codec: str) -> bytes:
        self._check()
        weights = np.asarray(weights)
        if weights.ndim != 2 or weights.dtype.kind not in "fiu":
            raise ValueError("Expected a finite 2D weight matrix")
        rows, cols = map(int, weights.shape)
        matrix_bytes(rows, cols, codec)
        if (
            isinstance(count, (bool, np.bool_))
            or not isinstance(count, (int, np.integer))
            or not 0 <= count <= 0xFFFFFFFF
        ):
            raise ValueError("Expected a nonnegative uint32 calibration count")
        with np.errstate(over="ignore", invalid="ignore"):
            w = np.ascontiguousarray(weights, dtype="f")
        if not np.isfinite(w).all():
            raise ValueError("Expected finite FP32 weights")
        g = np.asarray(gram)
        if g.shape != (cols, cols) or g.dtype.kind not in "fiu" or not np.isfinite(g).all():
            raise ValueError("Expected a finite square activation second moment")
        if codec == "q4":
            if self._q4 is None:
                with os.add_dll_directory(str(Path(os.environ["HIP_PATH"]) / "bin")):
                    self._q4_lib = ct.CDLL(str(self.encoder_dir / codec_spec(codec).library))
                self._q4 = hip_pack_q4(self._q4_lib)
            flat = w.reshape(-1, codec_spec(codec).block_weights)
            return b"".join(
                self._q4(flat[start : start + 16384]).tobytes() for start in range(0, len(flat), 16384)
            )
        if cols > 16384 or rows > 65535 or cols * max(cols, rows) >= 2**32:
            raise ValueError("Matrix exceeds HIP H64 workspace limits")
        with np.errstate(over="ignore", invalid="ignore"):
            raw = np.eye(cols, dtype="f") if count == 0 else np.ascontiguousarray(g, dtype="f")
        if not np.isfinite(raw).all():
            raise ValueError("Activation second moment exceeds FP32 range")
        return self.encode_h64_batch(w[None], raw[None], [count])[0].tobytes()

    def encode_h64_batch(self, weights, grams, counts):
        """One independent adaptive factorization per expert, shared across its rows."""
        self._check()
        weights, grams, counts = map(np.asarray, (weights, grams, counts))
        if weights.ndim != 3 or weights.dtype != np.float32 or not np.isfinite(weights).all():
            raise ValueError("Expected finite FP32 expert weights")
        n, rows, cols = weights.shape
        matrix_bytes(rows, cols, "h64")
        if not 1 <= n <= 32 or rows > 65535 or cols > 16384 or n * cols * max(cols, rows) >= 2**32:
            raise ValueError("Batch exceeds HIP H64 workspace limits")
        if (
            grams.shape != (n, cols, cols)
            or grams.dtype != np.float32
            or not np.isfinite(grams).all()
            or counts.shape != (n,)
            or counts.dtype.kind not in "iu"
            or np.any(counts < 0)
            or np.any(counts > 0xFFFFFFFF)
        ):
            raise ValueError("Invalid activation moments or counts")
        if np.any(counts == 0):
            grams = grams.copy()
            grams[counts == 0] = np.eye(cols, dtype="f")
        previous = self._sessions.get(cols)
        if previous is None or previous[0] < rows or previous[2] != n:
            if previous is not None:
                previous[1].close()
                del self._sessions[cols]
            session = HipEncoder(
                self.encoder_dir / codec_spec("h64").library, cols, rows, self._levels, batch_size=n, circular=True
            )
            self._sessions[cols] = (rows, session, n)
        session = self._sessions[cols][1]
        session.prepare_moments(grams, counts.clip(min=1), adaptive=True)
        return session.encode_batch(weights)
