"""Check independence of HIP workgroups without an inference pass."""
from pathlib import Path
import sys
import numpy as np
from hip_encoder import HipEncoder
from qwen3_trellis import levels


def run(dll):
    table = levels()
    rng = np.random.default_rng(20261223)
    with np.testing.assert_raises(ValueError):
        HipEncoder(dll, 64, 1, table, batch_size=33)
    for count, cols, rows in [(32, 64, 1), (2, 64, 1), (3, 128, 65), (4, 576, 71), (2, 1536, 33), (16, 64, 1)]:
        x = rng.standard_normal((count, 128, cols))
        grams = x.transpose(0, 2, 1) @ x / 128
        weights = rng.standard_normal((count, rows, cols), dtype=np.float32)
        # Identical inputs with distinct moments expose accidental factor sharing.
        weights[1] = weights[0]
        with HipEncoder(dll, cols, rows, table, batch_size=count) as group, \
                HipEncoder(dll, cols, rows, table) as single:
            for samples in (None, 128):
                expected, factors = [], []
                for gram, w in zip(grams, weights, strict=True):
                    single.prepare_gram(gram, samples=samples)
                    expected.append(single.encode(w))
                    factors.append(single.read_lower())
                group.prepare_batch(grams, samples=samples)
                np.testing.assert_array_equal(group.read_lower(), factors)
                np.testing.assert_array_equal(group.encode_batch(weights), expected)
                group.prepare_batch(grams[::-1], samples=samples)
                np.testing.assert_array_equal(group.encode_batch(weights[::-1]), expected[::-1])
                half = max(1, rows//2)
                np.testing.assert_array_equal(group.encode_batch(weights[::-1,:half]),
                                              np.stack(expected[::-1])[:, :half])
            with np.testing.assert_raises(ValueError):
                group.encode_batch(weights[:-1])
            bad = grams.copy()
            bad[-1,0,1] = np.inf
            with np.testing.assert_raises(ValueError):
                group.prepare_batch(bad)
            with np.testing.assert_raises(RuntimeError):
                group.encode_batch(weights)
            bad[-1] = np.eye(cols)
            bad[-1,0,0] = -10
            with np.testing.assert_raises(ValueError):
                group.prepare_batch(bad)
            group.prepare_batch(grams, samples=128)
            np.testing.assert_array_equal(group.encode_batch(weights), expected)
            counts = [cols*(i+2) for i in range(count)]
            group.prepare_batch(grams, samples=counts)
            for i, samples in enumerate(counts):
                single.prepare_gram(grams[i], samples=samples)
                np.testing.assert_array_equal(group.read_lower()[i], single.read_lower())
                np.testing.assert_array_equal(group.encode_batch(weights)[i], single.encode(weights[i]))
            with np.testing.assert_raises(ValueError):
                group.prepare_batch(grams, samples=counts[:-1])
            with np.testing.assert_raises(RuntimeError):
                group.encode_batch(weights)
            group.prepare_batch(grams)
            with np.testing.assert_raises(ValueError):
                group.prepare_gram(grams[0])
            with np.testing.assert_raises(RuntimeError):
                group.encode_batch(weights)
            group.prepare_batch(grams, samples=np.array(128))
            np.testing.assert_array_equal(group.encode_batch(weights), expected)
            print(count, cols, rows, "passed", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
