"""Verify the raw FP32 sum path against the FP64 host-normalized API."""
import sys
import numpy as np
from compare_ember import moment
from hip_encoder import HipEncoder
from qwen3_trellis import levels


def check(dll):
    rng = np.random.default_rng(42)
    for batch, n in [(1, 64), (3, 128), (32, 64), (2, 1024)]:
        counts = np.arange(batch, dtype=np.int64) + 243
        x = rng.normal(size=(batch, 243, n)).astype("f")
        raw = x.swapaxes(1, 2) @ x
        raw[:, 0, 31] += 1e-5
        weights = rng.standard_normal((batch, 8, n), dtype=np.float32)
        with HipEncoder(dll, n, 8, levels(), batch_size=batch) as worker:
            worker.prepare_batch(moment(raw, counts))
            expected = worker.read_lower()
            packed = worker.encode_batch(weights)
            worker.prepare_moments(raw, counts)
            np.testing.assert_array_equal(worker.read_lower(), expected)
            np.testing.assert_array_equal(worker.encode_batch(weights), packed)
            for bad in (np.nan, np.inf, 1e10):
                corrupt = raw.copy()
                corrupt[-1, 31, 0] = bad
                with np.testing.assert_raises(ValueError):
                    worker.prepare_moments(corrupt, counts)
                with np.testing.assert_raises(RuntimeError):
                    worker.read_lower()
            for wrong, num in [(raw.astype("d"), counts), (raw, counts[:-1]),
                               (raw, counts*0), (raw, counts+2**32),
                               (raw, counts.astype(float)), (raw[:, :-1], counts)]:
                with np.testing.assert_raises(ValueError):
                    worker.prepare_moments(wrong, num)
            worker.prepare_moments(raw, counts)
            np.testing.assert_array_equal(worker.read_lower(), expected)
        print(batch, n, "passed")


if __name__ == "__main__":
    check(sys.argv[1])
