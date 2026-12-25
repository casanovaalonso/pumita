"""Device-bound, single-width HIP workspace for independent LDLQ matrices."""

import ctypes as ct
import os
from pathlib import Path
from threading import current_thread

import numpy as np


def check(error, exc=RuntimeError):
    if error:
        raise exc(error.decode(errors="replace"))


class HipEncoder:
    def __init__(self, path, width, max_rows, table, *, batch_size=1, circular=False):
        if not (
            isinstance(width, int)
            and 0 < width <= 16384
            and width % 64 == 0
            and isinstance(max_rows, int)
            and 0 < max_rows <= 65535
        ):
            raise ValueError("Invalid HIP workspace dimensions")
        if (
            type(batch_size) is not int
            or not 1 <= batch_size <= 32
            or batch_size * width * max(width, max_rows) >= 2**32
        ):
            raise ValueError("Invalid batch size or index range")
        self._batch = batch_size
        table = np.ascontiguousarray(table, dtype="<f4")
        if table.shape != (4096,) or not np.isfinite(table).all():
            raise ValueError("Expected 4096 finite Trellis levels")
        self._width = width
        self._max_rows = max_rows
        self._owner = current_thread()
        self.ready = False
        with os.add_dll_directory(str(Path(os.environ["HIP_PATH"]) / "bin")):
            self.lib = lib = ct.CDLL(str(Path(path).resolve()))
        self.search_mode = getattr(lib, "trellis_mode", lambda: 0)()
        if self.search_mode not in (0, 1, 2) or (self.search_mode == 2) != circular:
            raise ValueError("DLL does not match the requested block format")
        ptr = ct.c_void_p
        lib.create_encoder.argtypes = [ct.POINTER(ptr), ct.c_uint, ct.c_uint, ptr]
        lib.prepare_encoder.argtypes = [ptr, ptr, ct.c_double, ct.c_uint]
        lib.pack_encoder.argtypes = [ptr, ptr, ptr, ct.c_uint, ct.c_uint]
        lib.read_factor.argtypes = [ptr, ptr, ct.c_uint]
        lib.read_factor.restype = ct.c_char_p
        lib.destroy_encoder.argtypes = [ptr]
        lib.destroy_encoder.restype = None
        for fn in (lib.create_encoder, lib.prepare_encoder, lib.pack_encoder):
            fn.restype = ct.c_char_p
        self.handle = ptr()
        if batch_size == 1:
            check(lib.create_encoder(ct.byref(self.handle), width, max_rows, table.ctypes.data))
        else:
            lib.prepare_batch.argtypes = [ptr, ptr, ptr, ct.c_uint, ct.c_uint]
            lib.prepare_batch.restype = ct.c_char_p
            for name, old in (
                ("create_batch", lib.create_encoder),
                ("pack_batch", lib.pack_encoder),
                ("read_batch", lib.read_factor),
            ):
                fn = getattr(lib, name)
                fn.argtypes = [*old.argtypes, ct.c_uint]
                fn.restype = ct.c_char_p
            check(lib.create_batch(ct.byref(self.handle), width, max_rows, table.ctypes.data, batch_size))

    def __enter__(self):
        return self

    def _check_owner(self):
        if self._owner is not current_thread():
            raise RuntimeError("Use the HIP workspace on its creating thread")

    def close(self):
        self._check_owner()
        if self.handle:
            self.ready = False
            self.lib.destroy_encoder(self.handle)
            self.handle = None

    def __exit__(self, *exc):
        self.close()

    def prepare_gram(self, gram, *, samples=None):
        self._check_owner()
        self.ready = False
        if self._batch != 1:
            raise ValueError("Use prepare_batch for independent Grams")
        self.prepare_batch(np.asarray(gram)[None], samples=samples)

    def prepare_batch(self, grams, *, samples=None):
        """One Gram per matrix and either a common sample count or one per matrix."""
        self._check_owner()
        self.ready = False
        if not self.handle:
            raise RuntimeError("Closed HIP encoder")
        if isinstance(samples, np.ndarray) and samples.ndim == 0:
            samples = samples.item()
        counts = [samples] * self._batch if samples is None or np.isscalar(samples) else list(samples)
        if len(counts) != self._batch or any(
            x is not None and (isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1)
            for x in counts
        ):
            raise ValueError("Expected one positive calibration row count per matrix")
        ratios = np.array([0.05 if x is None else min(1.0, self._width / int(x)) for x in counts])
        gram = np.ascontiguousarray(grams, dtype=np.float64)
        if gram.shape != (self._batch, self._width, self._width):
            raise ValueError("Mismatched Gram width")
        if self._batch == 1:
            error = self.lib.prepare_encoder(self.handle, gram.ctypes.data, ratios[0], self._width)
        else:
            error = self.lib.prepare_batch(
                self.handle, gram.ctypes.data, ratios.ctypes.data, self._width, len(gram)
            )
        if error and error.startswith((b"Dpotrf devInfo ", b"Invalid Gram")):
            check(error, ValueError)
        check(error)
        self.ready = True

    def prepare_moments(self, raw, counts, *, adaptive=False):
        """Normalize FP32 X.T @ X sums on device. Default ridge is 5%."""
        self._check_owner()
        self.ready = False
        if not self.handle:
            raise RuntimeError("Closed HIP encoder")
        raw = np.ascontiguousarray(raw)
        counts = np.asarray(counts)
        if raw.shape != (self._batch, self._width, self._width) or raw.dtype != np.float32:
            raise ValueError("Expected FP32 moment sums [batch,width,width]")
        if (
            counts.shape != (self._batch,)
            or counts.dtype.kind not in "iu"
            or np.any(counts < 1)
            or np.any(counts > 0xFFFFFFFF)
        ):
            raise ValueError("Expected one positive uint32 count per matrix")
        counts = np.ascontiguousarray(counts, dtype=np.uint32)
        fn = self.lib.prepare_adaptive_moments if adaptive else self.lib.prepare_moments
        fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_uint, ct.c_uint]
        fn.restype = ct.c_char_p
        error = fn(self.handle, raw.ctypes.data, counts.ctypes.data, self._width, self._batch)
        if error and error.startswith((b"Dpotrf devInfo ", b"Invalid Gram")):
            check(error, ValueError)
        check(error)
        self.ready = True

    def read_lower(self):
        """Debug only. Retrieve the FP64 lower triangle for residual checks."""
        self._check_owner()
        if not self.ready:
            raise RuntimeError("Prepare a Gram first")
        out = np.empty((self._batch, self._width, self._width), dtype=np.float64)
        if self._batch == 1:
            check(self.lib.read_factor(self.handle, out.ctypes.data, self._width))
            return np.tril(out[0].T)
        check(self.lib.read_batch(self.handle, out.ctypes.data, self._width, len(out)))
        return np.tril(out.swapaxes(1, 2))

    def encode(self, weights):
        if self._batch != 1:
            raise ValueError("Use encode_batch for independent weights")
        return self.encode_batch(np.asarray(weights)[None])[0]

    def encode_batch(self, weights, *, output_h128=False, refit=False):
        """Experimental output_h128 payloads require an extra inverse at decode."""
        self._check_owner()
        if not self.ready:
            raise RuntimeError("Prepare a Gram first")
        weights = np.ascontiguousarray(weights)
        if (
            weights.ndim != 3
            or weights.shape[2] != self._width
            or len(weights) != self._batch
            or not 0 < weights.shape[1] <= self._max_rows
            or weights.dtype != np.float32
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Expected finite FP32 weights within workspace limits")
        packed = np.empty((*weights.shape[:2], self._width // 64 * 18), dtype="u1")
        args = (self.handle, weights.ctypes.data, packed.ctypes.data, *weights.shape[1:])
        if refit:
            if output_h128:
                raise ValueError("Refit requires the original output basis")
            fn = self.lib.pack_refitted
            fn.argtypes = [*self.lib.pack_encoder.argtypes, ct.c_uint, ct.c_uint]
            fn.restype = ct.c_char_p
            check(fn(*args, len(weights), int(self.search_mode == 2)))
        elif self.search_mode == 2:
            if output_h128:
                raise ValueError("Circular blocks do not support output rotation")
            fn = self.lib.pack_circular
            fn.argtypes = [*self.lib.pack_encoder.argtypes, ct.c_uint]
            fn.restype = ct.c_char_p
            check(fn(*args, len(weights)))
        elif output_h128:
            if weights.shape[1] % 128:
                raise ValueError("Expected complete H128 output blocks")
            fn = self.lib.pack_output_h128
            fn.argtypes = [*self.lib.pack_encoder.argtypes, ct.c_uint]
            fn.restype = ct.c_char_p
            check(fn(*args, len(weights)))
        elif self._batch == 1:
            check(self.lib.pack_encoder(*args))
        else:
            check(self.lib.pack_batch(*args, len(weights)))
        return packed
