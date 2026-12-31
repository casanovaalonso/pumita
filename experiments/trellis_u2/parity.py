"""Check the first 16 experts of a raw U2 half-layer against Caldera HIP."""

import ctypes as ct
import sys
from pathlib import Path

import numpy as np
import torch
from codec import direct, unpack
from hip_cli import run_and_exit

D = Path(__file__).resolve().parent


def check_encoder():
    """Test a small projection and inject one silent inverse error after a real solve."""
    from solver_gpu import checked
    from vertical import Encoder

    op = Encoder()
    try:
        torch.manual_seed(9070)
        x = torch.randn(2, 160, 128, device="cuda")
        gram = x.mT @ x / 160
        gram.diagonal(dim1=1, dim2=2).add_(0.5)
        order, u = op.factor(gram.clone(), [160, 160])
        payload = op.project(torch.randn(2, 256, 128, device="cuda"), order, u)
        assert all(np.isfinite(unpack(raw, 256, 128)).all() for raw in payload)

        class Damaged:
            @staticmethod
            def solve(a, info):
                op.op.solve(a, info)
                # Inject an invalid factor without changing the success flag.
                a[0].zero_()

        records = []
        checked(Damaged(), gram, records)
        assert "0" in records[0]["fp64"] and not records[0]["failure"]
        print("Small HIP projection and FP64 recovery passed", flush=True)
    finally:
        op.close()


def verify(file):
    lib = ct.CDLL(str(D / "parity.dll"))
    p, i = ct.c_void_p, ct.c_int
    lib.project.argtypes = [p] * 8 + [i, i, p]
    lib.unpack.argtypes = [p] * 4
    rng = np.random.default_rng(9070)
    weights = np.fromfile(file, "u1", count=16 * 884736).reshape(16, 3, 294912)
    cpu = []
    bank = torch.from_numpy(weights).cuda()
    stream = torch.cuda.current_stream().cuda_stream
    gu = torch.empty((1024, 2048), dtype=torch.float16, device="cuda")
    dn = torch.empty((2048, 512), dtype=torch.float16, device="cuda")
    for j in range(len(weights)):
        w = [
            direct(v, *shape)
            for v, shape in zip(weights[j], ((512, 2048), (512, 2048), (2048, 512)))
        ]
        cpu.append(w)
        assert lib.unpack(bank[j].data_ptr(), gu.data_ptr(), dn.data_ptr(), stream) == 0
        assert np.array_equal(
            gu.cpu().numpy().reshape(512, 2, 2048), np.stack(w[:2], 1).astype("f2")
        )
        assert np.array_equal(dn.cpu().numpy(), w[2].astype("f2"))
    print("prefill 16/16 bit exact", flush=True)
    tested = []
    for n in (1, 2, 3, 4, 8, 17, 64):
        x = rng.normal(size=(n, 2048)).astype("f")
        route = np.array([rng.permutation(16)[:8] for j in range(n)])
        if n > 1:
            route[1] = route[0][::-1]
        ids = route.flatten()
        ref = np.zeros((n * 8, 2048), "f")
        for j, (g, u, d) in enumerate(cpu):
            (ix,) = np.where(ids == j)
            a = x[ix // 8]
            v = a @ g.T
            ref[ix] = (v / (1 + np.exp(-v)) * (a @ u.T)) @ d.T
        ind = ids.argsort(kind="stable")
        counts = np.bincount(ids, minlength=16)
        active = np.where(counts > 0)[0]

        def ints(y):
            return torch.tensor(y, dtype=torch.int32, device="cuda")

        pointers = torch.tensor(
            [bank[j].data_ptr() for j in active], dtype=torch.int64, device="cuda"
        )
        plans = [
            pointers,
            ints([0] + list(np.cumsum(counts[active]))),
            ints([len(active)]),
            ints(ind),
            ints(ind // 8),
            torch.from_numpy(x).cuda(),
            torch.empty(n * 8 * 3072, device="cuda"),
            torch.full((n * 8, 2048), float("nan"), device="cuda"),
        ]
        for gy in (1, len(active), n * 8):
            assert lib.project(*[v.data_ptr() for v in plans], n * 8, int(gy), stream) == 0
            y = plans[-1].cpu().numpy()
            absmax = np.max(np.abs(y - ref))
            rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
            tested.append(dict(n=n, groups=gy, relative=rel.item(), absmax=absmax.item()))
            assert np.isfinite(y).all() and rel < 1e-5, (n, gy, rel, absmax)
            plans[-1].fill_(float("nan"))
    print("grouped decode", len(tested), max(r["relative"] for r in tested), flush=True)


def main():
    check_encoder()
    verify(Path(sys.argv[1]))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Run python parity.py HALF_LAYER.bin without -O")
    run_and_exit(main)
