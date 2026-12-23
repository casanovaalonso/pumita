"""Verify the standalone encoder through Caldera's independent Python decoder."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build/stq-cpu"
DEFAULT_READER = BUILD / "caldera"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=DEFAULT_READER)
    parser.add_argument("--exe", type=Path, default=BUILD / "sushi-cpu.exe")
    parser.add_argument("--in-dim", type=int, default=128)
    parser.add_argument("--out-dim", type=int, default=128)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.reader))
    import stq

    k, m = args.in_dim, args.out_dim
    rng = np.random.default_rng(42)
    w = rng.normal(0, 0.02, (m, k)).astype("<f4")
    x = rng.normal(size=(2 * k, k)).astype("<f4")
    h = (x.T @ x / len(x)).astype("<f4")
    name = f"check-{args.exe.stem}-{k}x{m}"
    w_path, h_path, out = (BUILD / f"{name}-{p}.bin" for p in ("w", "h", "out"))
    w.tofile(w_path)
    h.tofile(h_path)
    start = time.perf_counter()
    subprocess.run([args.exe, w_path, h_path, out, str(k), str(m)], check=True)
    seconds = time.perf_counter() - start
    data = np.fromfile(out, dtype="<u2")
    n = 36
    it, ot = k // 16, m // 16
    if data.size != it * ot * n + k + m:
        raise ValueError(f"Unexpected output length: {data.size} words")
    codes = data[:-(k+m)].reshape(it, ot, n)
    suh = data[-(k+m):-m].view("<f2")
    svh = data[-m:].view("<f2")
    pm = codes.reshape(it, ot // 2, 2, n).transpose(1, 0, 2, 3).copy()
    restored = stq.pair_major_to_pack(pm, it, ot, n)
    np.testing.assert_array_equal(restored, codes)
    recon = stq.weight(restored, suh, svh, n).T
    mse = ((recon - w) ** 2).sum() / (w ** 2).sum()
    loss = ((x @ (recon - w).T) ** 2).sum() / ((x @ w.T) ** 2).sum()
    print(f"wall_s={seconds:.4f} rel_weight_sse={mse:.8f} rel_output_sse={loss:.8f}")
    if not (0 < mse < 0.35 and 0 < loss < 0.35):
        raise ValueError("Reconstruction failed the smoke-test bounds")


if __name__ == "__main__":
    main()
