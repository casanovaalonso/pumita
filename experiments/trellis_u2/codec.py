"""Circular L15 labels with a local FP32 scale for each group of 128 weights."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def projection():
    lib = ct.CDLL(str(Path(__file__).with_name("blocks.dll")))
    lib.project.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 5
    lib.project.restype = ct.c_int
    return lib


def values(L):
    h = (np.arange(1 << L, dtype=np.uint64) * 0xB5297B + 0x2545F491).astype("<u4")
    return ((h.view("u1").reshape(-1, 4) & 63).sum(1, dtype="i4") - 126).astype("f")


def rotate(x):
    y = np.array(x, dtype="f", order="C", copy=True)
    for h in [1, 2, 4, 8, 16, 32, 64]:
        z = y.reshape(-1, 2, h)
        a, b = z[:, 0].copy(), z[:, 1].copy()
        z[:, 0], z[:, 1] = a + b, a - b
    return y


def expand(codes, scale, lut):
    # Reconstruct independently from circular code windows, including 15-bit truncated symbols.
    state = np.zeros_like(codes, dtype="u4")
    for lag in range(8):
        state |= np.roll(codes.reshape(-1, 128, codes.shape[1]), lag, axis=1).reshape(
            codes.shape
        ).astype("u4") << (lag * 2)
    return lut[state & (len(lut) - 1)] * scale[:, None]


def tile(w, u, scale, lut):
    codes = np.empty(w.shape, "u1")
    scales = np.ascontiguousarray(scale.T)
    rc = projection().project(
        15,
        w.shape[1],
        w.ctypes.data,
        u.ctypes.data,
        scales.ctypes.data,
        lut.ctypes.data,
        codes.ctypes.data,
    )
    assert rc == 0
    return codes


def encode(w, train):
    if (
        w.ndim != 2
        or len(w) % 128
        or w.shape[1] % 128
        or train.ndim != 2
        or train.shape[1] != w.shape[1]
    ):
        raise ValueError("Expected 128-aligned weights and matching training rows")
    L = 15
    lut = values(L)
    target = rotate(w)
    scl = (
        np.sqrt(np.mean(target.astype("d").reshape(len(w), -1, 128) ** 2, axis=2))
        * 1.04
        / np.sqrt(np.mean(lut.astype("d") ** 2))
    ).astype("f")
    assert np.all(scl > 0)
    if len(train):
        z = rotate(train).astype("d")
        gram = z.T @ z / len(z)
        diag = np.diag(gram)
        if not diag.mean() > 0:
            raise ValueError("zero energy")
        order = np.argsort(-diag, kind="stable")
        gram = gram[order][:, order]
        gram.flat[:: len(gram) + 1] += diag.mean() * min(1.0, train.shape[1] / len(train))
        u = np.linalg.cholesky(np.linalg.inv(gram)).T.copy().astype("f")
    else:
        # Identity metric, natural column order, no inter-column compensation.
        order = np.arange(target.shape[1])
        u = np.eye(len(order), dtype="f")
    v = np.ascontiguousarray(target[:, order])
    sc = scl[:, order // 128]
    with ThreadPoolExecutor(max_workers=8) as pool:
        fs = [
            pool.submit(tile, v[r : r + 128], u, sc[r : r + 128], lut)
            for r in range(0, len(v), 128)
        ]
        codes = np.concatenate([f.result() for f in fs])
    inv = np.argsort(order)
    quad = np.ascontiguousarray(codes[:, inv]).reshape(-1, 4)
    packed = quad[:, 0] | (quad[:, 1] << 2) | (quad[:, 2] << 4) | (quad[:, 3] << 6)
    unpacked = ((packed[:, None] >> np.array([0, 2, 4, 6], dtype="u1")) & 3).reshape(codes.shape)
    restored = expand(unpacked, np.ones(len(w), dtype="f"), lut) * np.repeat(scl, 128, axis=1)
    assert np.array_equal(restored, v[:, inv])
    return rotate(restored) / 128, packed, scl


def unpack(raw, n, k):
    # Independent serial state machine on each column from the last eight symbols.
    assert len(raw) == n * k * 18 // 64
    code = np.frombuffer(raw, "u1", count=n * k // 4).reshape(n, k // 4)
    code = np.stack([(code >> (2 * i)) & 3 for i in range(4)], axis=2).reshape(n // 128, 128, k)
    scale = np.frombuffer(raw, "<f4", offset=n * k // 4).reshape(n, k // 128)
    idx = np.zeros((n // 128, k), dtype="u4")
    lut = values(15)
    out = np.empty_like(code, dtype="f")
    for j in range(-8, 128):
        idx = (idx * 4 + code[:, j, :]) & 32767
        if j == -1:
            seam = idx.copy()
        if j >= 0:
            out[:, j, :] = lut[idx]
    assert np.array_equal(idx, seam)
    return rotate((out.reshape(n, -1, 128) * scale[:, :, None]).reshape(n, k)) / 128


def repack(payload, n, k):
    b = len(payload)
    # First vertical row in the high bits of each 16-bit window.
    q = payload[:, : n * k // 4].reshape(b, n // 8, 8, k // 4)
    words = np.zeros((b, n // 8, k), dtype="<u2")
    for j in range(8):
        words <<= 2
        for t in range(4):
            words[:, :, t::4] |= (q[:, :, j, :] >> (2 * t)) & 3
    scales = payload[:, n * k // 4 :].copy().view("<f4").reshape(b, n, k // 128)
    assert np.isfinite(scales).all() and (scales > 0).all() and (scales < 512).all()
    # Check every symbol, including stream boundaries, against the source bytes.
    for j in range(8):
        v = (words >> (14 - 2 * j)) & 3
        assert np.array_equal(
            q[:, :, j, :],
            v[:, :, 0::4] | (v[:, :, 1::4] << 2) | (v[:, :, 2::4] << 4) | (v[:, :, 3::4] << 6),
        )
    return np.concatenate(
        [words.view("u1").reshape(b, -1, 262144), scales.view("u1").reshape(b, -1, 32768)], axis=2
    )


def direct(matrix, n, k):
    codes = matrix[:262144].view("<u2").reshape(n // 128, 16, k).astype("u4")
    scale = matrix[262144:].view("<f4").reshape(n, k // 128)
    idx = (np.roll(codes, 1, 1) << 16) | codes
    a = np.stack([(idx >> (14 - 2 * j)) & 32767 for j in range(8)], axis=2).reshape(n, k)
    return rotate((values(15)[a].reshape(n, -1, 128) * scale[:, :, None]).reshape(n, k)) / 128
