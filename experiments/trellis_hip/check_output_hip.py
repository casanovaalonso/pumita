"""Cross-check the optional output rotation against explicit CPU preprocessing."""
import sys
from pathlib import Path
import numpy as np
from hip_encoder import HipEncoder
from output_rotation import rotate
from qwen3_trellis import levels

def main(dll):
    rng = np.random.default_rng(9070)
    for batch, rows, width in [(1, 128, 64), (3, 384, 512)]:
        w = rng.standard_normal((batch, rows, width), dtype="f")
        gram = np.tile(np.eye(width, dtype="f"), (batch, 1, 1))
        with HipEncoder(Path(dll), width, rows, levels(), batch_size=batch) as encoder:
            encoder.prepare_moments(gram, np.ones(batch, "u4"))
            expected = encoder.encode_batch(rotate(w))
            actual = encoder.encode_batch(w, output_h128=True)
            np.testing.assert_array_equal(actual, expected)
            if np.array_equal(actual, encoder.encode_batch(w)):
                raise AssertionError("Output transform inactive")
            try:
                encoder.encode_batch(w[:, :64], output_h128=True)
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted a partial output block")
    print("Signed output H128 agrees byte-for-byte with CPU preprocessing")

if __name__ == "__main__":
    main(sys.argv[1])
