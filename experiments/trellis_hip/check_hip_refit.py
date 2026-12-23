"""Cross-check scale-only device refitting against an explicit activation loss."""
import argparse
from pathlib import Path
import numpy as np
from hip_encoder import HipEncoder
from qwen_layer import decode_our, levels
from qwen_refit import row_gains
from evaluation.ember_joint import fold_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    parser.add_argument("--circular", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(9070)
    for count, n, rows in [(1, 64, 5), (3, 512, 16), (2, 2048, 8)]:
        a = rng.standard_normal((count, 137, n), dtype="f")
        gram = a.transpose(0, 2, 1) @ a
        w = rng.standard_normal((count, rows, n), dtype="f")
        w[:, 0] = 0.
        with HipEncoder(args.dll, n, rows, levels(), batch_size=count, circular=args.circular) as enc:
            enc.prepare_moments(gram, np.full(count, 137, "u4"))
            base = enc.encode_batch(w)
            refit = enc.encode_batch(w, refit=True)
            np.testing.assert_array_equal(refit, enc.encode_batch(w, refit=True))
        expected = base.copy()
        for i in range(count):
            q = decode_our(base[i], (rows, n), args.circular)
            gain = row_gains(a[i], w[i], q)
            fold_rows(expected[i], gain, high=False)
        np.testing.assert_array_equal(base.reshape(-1,18)[:,2:], refit.reshape(-1,18)[:,2:])
        scales = lambda b: b.reshape(-1,18)[:,:2].view("<u2").astype("i4")
        diff = abs(scales(expected) - scales(refit))
        if diff.max() > 1 or np.array_equal(base, refit):
            raise AssertionError(f"Bad channel refit, max FP16 ULP {diff.max()}")
        print(n, "max scale ULP", diff.max(), "changed vs CPU", np.count_nonzero(diff))


if __name__ == "__main__":
    main()
