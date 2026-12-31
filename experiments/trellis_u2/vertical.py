"""Adaptive MAD-L15 U2, full state enumeration and sequential GPTQ."""

import ctypes as ct
from pathlib import Path

import numpy as np
import torch
from codec import direct, repack, unpack, values
from solver_gpu import Solver, checked

D = Path(__file__).resolve().parent


def fwht(x):
    shape = x.shape
    z = x.contiguous().clone()
    for h in (1, 2, 4, 8, 16, 32, 64):
        v = z.view(-1, 2, h)
        a, b = v[:, 0].clone(), v[:, 1].clone()
        torch.add(a, b, out=v[:, 0])
        torch.sub(a, b, out=v[:, 1])
    return z.reshape(shape)


class Encoder:
    def __init__(self):
        self.lib = ct.CDLL(str(D / "vertical.dll"))
        f = self.lib.launch
        f.argtypes = [ct.c_void_p] * 8 + [ct.c_int] * 4 + [ct.c_void_p]
        f.restype = ct.c_int
        self.launch = f
        self.op = Solver()
        self.extra = []
        lut = values(15)
        self.rms = np.sqrt(np.mean(lut.astype("d") ** 2))
        self.lut = torch.from_numpy(lut).cuda()

    def close(self):
        self.op.close()

    def factor(self, g, count):
        b, k, _ = g.shape
        diagonal = g.diagonal(dim1=1, dim2=2)
        bad = diagonal.mean(1) <= 0
        if bad.any().item():
            if any(count[j] for j in bad.nonzero().view(-1).cpu().tolist()):
                raise ValueError("zero training energy")
            g[bad] = torch.eye(k, device="cuda")
        order = diagonal.argsort(dim=1, descending=True, stable=True)
        ridge = torch.tensor(
            [min(1, k / max(n, 1)) for n in count], device="cuda", dtype=torch.float32
        )
        diagonal.add_((diagonal.mean(1) * ridge)[:, None])
        v = g.gather(1, order[:, :, None].expand(-1, -1, k))
        v = v.gather(2, order[:, None, :].expand(-1, k, -1))
        u = checked(self.op, v, self.extra)
        assert torch.isfinite(u).all() and (u.diagonal(dim1=1, dim2=2) > 0).all()
        return order, u.contiguous()

    def project(self, w, order, u):
        b, n, k = w.shape
        assert n % 256 == 0 and k % 128 == 0 and w.dtype == torch.float and w.is_cuda
        target = fwht(w)
        scales = (
            target.view(b, n, -1, 128).double().square().mean(3).sqrt() * (1.04 / self.rms)
        ).float()
        del w
        assert (scales > 0).all() and torch.isfinite(scales).all()
        sc = scales.transpose(1, 2).contiguous()
        r = target.transpose(1, 2).gather(1, order[:, :, None].expand(-1, -1, n)).contiguous()
        del target
        key = order.int().contiguous()
        hist = torch.empty((b * n // 128, 128, 512), dtype=torch.int32, device="cuda")
        sym = torch.full_like(r, 255, dtype=torch.uint8)
        err = torch.empty((b, 32, n), device="cuda")
        stream = torch.cuda.current_stream().cuda_stream
        for start in range(0, k, 32):
            rc = self.launch(
                *[t.data_ptr() for t in (r, sc, self.lut, hist, sym, err, key, u)],
                k,
                n,
                b,
                start,
                stream,
            )
            if rc:
                raise RuntimeError("HIP launch %d" % rc)
            end = start + 32
            if end < k:
                r[:, end:].baddbmm_(u[:, start:end, end:].mT, err, alpha=-1)
        if sym.max().item() > 3 or not torch.isfinite(err).all():
            raise ValueError("invalid symbols or feedback")
        s = sym.transpose(1, 2).contiguous().view(b, n, k // 4, 4)
        packed = s[:, :, :, 0] | (s[:, :, :, 1] << 2) | (s[:, :, :, 2] << 4) | (s[:, :, :, 3] << 6)
        payload = (
            torch.cat((packed.view(b, -1), scales.view(torch.uint8).view(b, -1)), 1).cpu().numpy()
        )
        assert payload.shape == (b, n * k * 18 // 64)
        return payload


def input_tensor(x):
    return torch.from_numpy(np.array(x, copy=True)).view(torch.bfloat16).cuda().float()


def prepare(x, routes, weight):
    n = len(routes)
    g = torch.empty((n, 2048, 2048), device="cuda")
    h = torch.empty((n, 512, 512), device="cuda")
    for j, idx in enumerate(routes):
        if not len(idx):
            g[j].zero_()
            h[j].zero_()
            continue
        for start in range(0, len(idx), 8192):
            a = x.index_select(0, torch.from_numpy(idx[start : start + 8192]).cuda())
            v = a @ weight[j].mT
            mid = torch.nn.functional.silu(v[:, :512]) * v[:, 512:]
            r = fwht(a)
            s = fwht(mid)
            g[j].addmm_(r.mT, r, beta=int(start > 0), alpha=1 / len(idx))
            h[j].addmm_(s.mT, s, beta=int(start > 0), alpha=1 / len(idx))
    assert torch.isfinite(g).all() and torch.isfinite(h).all()
    return g, h


def make(op, gu, down, rows, x):
    counts = [len(r) for r in rows]
    w = input_tensor(gu)
    g, h = prepare(x, rows, w)
    order, u = op.factor(g, counts)
    del g
    q = op.project(w, order, u)
    del w, u, order
    torch.cuda.empty_cache()
    order, u = op.factor(h, counts)
    del h
    r = op.project(input_tensor(down), order, u)
    a = repack(q, 1024, 2048)
    b = repack(r, 2048, 512)
    data = np.concatenate((a, b), 1)
    for j in (0, len(q) // 2, len(q) - 1):
        m = np.concatenate([direct(z, 512, 2048) for z in data[j, :2]])
        t = direct(data[j, 2], 2048, 512)
        assert np.array_equal(m, unpack(q[j], 1024, 2048)) and np.array_equal(
            t, unpack(r[j], 2048, 512)
        )
    return data
