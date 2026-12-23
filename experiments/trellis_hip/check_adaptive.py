"""Cross-check device normalization and adaptive damping against host preparation."""
import argparse
from pathlib import Path
import numpy as np
from hip_encoder import HipEncoder
from qwen3_trellis import levels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path, nargs="+")
    args = parser.parse_args()
    rng = np.random.default_rng(20261223)
    for dll in args.dll:
        for n in (128, 512, 2048):
            counts = np.array([43, n+31], dtype="u4")
            raw = np.stack([a.T @ a for a in (rng.normal(size=(k,n)).astype("f") for k in counts)])
            means = raw.astype("d") / counts[:,None,None]
            weights = rng.normal(size=(2, 8, n)).astype("f")
            with HipEncoder(dll, n, 8, levels(), batch_size=2) as enc:
                enc.prepare_batch((means+means.swapaxes(1,2))*.5, samples=counts)
                expected = enc.encode_batch(weights)
                enc.prepare_moments(raw, counts, adaptive=True)
                np.testing.assert_array_equal(enc.encode_batch(weights), expected)
                enc.prepare_moments(raw, counts)
                if np.array_equal(enc.encode_batch(weights), expected):
                    raise AssertionError("Fixture does not exercise adaptive ridge")
            print("PASS adaptive", dll.parent.name, n, expected.nbytes, "bytes")


if __name__ == "__main__":
    main()
