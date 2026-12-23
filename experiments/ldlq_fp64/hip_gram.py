"""Optional native HIP FP64 rotation and Cholesky for isolated comparisons."""
import ctypes as ct
import os
from pathlib import Path
import numpy as np
from quant_amd.gguf_encoder import _checked_gram, _ridge, _pack_factor


class HipGram:
    def __init__(self, path, width):
        if not isinstance(width, int) or not 0 < width <= 4096 or width % 64:
            raise ValueError("Expected a multiple of 64 up to 4096")
        with os.add_dll_directory(str(Path(os.environ["HIP_PATH"]) / "bin")):
            self.lib = lib = ct.CDLL(str(Path(path).resolve()))
        ptr = ct.c_void_p
        lib.create_gram.argtypes = [ct.POINTER(ptr), ct.c_int]
        lib.rotate_gram.argtypes = [ptr, ptr, ptr]
        lib.factor_gram.argtypes = [ptr, ct.c_double, ptr]
        lib.destroy_gram.argtypes = [ptr]
        lib.destroy_gram.restype = None
        self.width = width
        self.handle = ptr()
        status = lib.create_gram(ct.byref(self.handle), width)
        if status:
            self.close()
            raise RuntimeError(f"HIP workspace creation failed ({status})")

    def __enter__(self):
        return self

    def close(self):
        if self.handle:
            self.lib.destroy_gram(self.handle)
            self.handle = None

    def __exit__(self, *exc):
        self.close()

    def lower(self, gram, ratio):
        if not self.handle or gram.shape != (self.width, self.width):
            raise ValueError("Invalid HIP workspace or matrix size")
        gram = np.ascontiguousarray(gram, dtype=np.float64)
        diag = np.empty(self.width, dtype=np.float64)
        status = self.lib.rotate_gram(self.handle, gram.ctypes.data, diag.ctypes.data)
        if status:
            raise RuntimeError(f"HIP rotation failed ({status})")
        lower = np.empty_like(gram)
        status = self.lib.factor_gram(self.handle, _ridge(diag, ratio), lower.ctypes.data)
        if status > 0:
            raise ValueError(f"Cholesky failed at leading minor {status}")
        if status < 0:
            raise RuntimeError(f"HIP factorization failed ({status})")
        return lower

    def prepare_gram(self, gram, *, samples=None):
        gram, ratio = _checked_gram(gram, samples)
        return _pack_factor(self.lower(gram, ratio))
