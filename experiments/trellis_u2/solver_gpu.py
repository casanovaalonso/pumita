"""Validate each inverse factor before allowing any GPTQ feedback."""

import ctypes as ct
import os
from pathlib import Path

import numpy as np
import torch

sdk = Path(os.environ["HIP_PATH"]) / "bin"
dlls = os.add_dll_directory(str(sdk))
binary = ct.WinDLL(str(sdk / "rocblas.dll"))
solver = ct.WinDLL(str(sdk / "rocsolver.dll"))
p = ct.c_void_p
i = ct.c_int


def must(rc):
    if rc != 0:
        raise ValueError("rocsolver failure %d" % rc)


class Solver:
    def __init__(self):
        self.h = p()
        must(binary.rocblas_create_handle(ct.byref(self.h)))
        must(binary.rocblas_set_stream(self.h, p(torch.cuda.current_stream().cuda_stream)))
        self.chol = solver.rocsolver_spotrf_strided_batched
        self.inv = solver.rocsolver_strtri_strided_batched
        self.chol.argtypes = [p, i, i, p, i, ct.c_longlong, p, i]
        self.inv.argtypes = [p, i, i, i, p, i, ct.c_longlong, p, i]

    def solve(self, a, info):
        k = a.shape[1]
        must(self.chol(self.h, 121, k, a.data_ptr(), k, k * k, info[0].data_ptr(), len(a)))
        must(self.inv(self.h, 121, 131, k, a.data_ptr(), k, k * k, info[1].data_ptr(), len(a)))

    def close(self):
        must(binary.rocblas_destroy_handle(self.h))


def symmetric(matrix):
    # Upper triangle in the original order is the one read by potrf after reversal.
    return np.triu(matrix) + np.triu(matrix, 1).T


def checked(s, g, records):
    b, k, _ = g.shape
    if not g.is_cuda or g.dtype != torch.float32 or g.shape != (b, k, k) or min(b, k) < 1:
        raise ValueError("Expected a batch of square FP32 matrices on the GPU")
    # Bound each Cholesky and triangular inverse to at most 16 matrices.
    u = torch.empty_like(g)
    info = torch.empty(2, b, dtype=torch.int32, device="cuda")
    for start in range(0, b, 16):
        sl = slice(start, start + 16)
        a = g[sl].flip(1, 2).contiguous()
        s.solve(a, info[:, sl])
        u[sl].copy_(a.tril_().flip(1, 2))
        del a
    failures = torch.where((info != 0).any(0))[0].cpu().tolist()
    eye = torch.eye(k, device="cuda")

    def errors():
        def error(v, z):
            ref = z.triu() + z.triu(1).mT
            return ((v @ ref) @ v.mT - eye).abs().amax(dim=(1, 2))

        return torch.cat([error(v, z) for v, z in zip(u.split(8), g.split(8))]).cpu().numpy()

    err = errors()
    redo = sorted(set(failures) | set(np.where((err > 0.003) | ~np.isfinite(err))[0].tolist()))
    rec = dict(width=k, failure={str(i): info[:, i].cpu().tolist() for i in failures}, fp64={})
    if redo:
        print("exceptional", k, rec, redo, err[redo].tolist(), flush=True)
    for i in redo:
        matrix = symmetric(g[i].cpu().numpy().astype("d"))
        chol = np.linalg.cholesky(matrix[::-1, ::-1])
        v = np.linalg.solve(chol, np.eye(k))[::-1, ::-1].copy()
        delta = float(np.max(np.abs(v @ matrix @ v.T - np.eye(k))))
        if not delta < 1e-6:
            raise ArithmeticError("FP64 recovery failed")
        print("FP64", k, i, rec["failure"].get(str(i)), delta, flush=True)
        rec["fp64"][str(i)] = delta
        u[i].copy_(torch.from_numpy(v.astype("f")))
    if redo:
        err = errors()
    rec["max_residual"] = float(np.max(err))
    if not np.isfinite(err).all() or rec["max_residual"] > 0.003:
        raise ArithmeticError(rec)
    records.append(rec)
    return u
