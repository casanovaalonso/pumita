"""Matrix-level correctness checks. Does not instantiate a language model."""
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from qwen3_trellis import levels, init_device
from quant_amd.gguf_encoder import encode, prepare_gram
from hip_encoder import HipEncoder


def run(library, vk):
    rng = np.random.default_rng(42)
    table = levels()
    dev = init_device("AMD Radeon RX 9070 XT", dll=vk)
    try:
        cases = [(64, 1), (64, 65), (128, 31), (576, 128), (1536, 65)]
        for n, rows in cases:
            with HipEncoder(library, n, rows, table) as enc:
                weights = rng.standard_normal((rows, n), dtype=np.float32)
                weights[-1] = 0
                x = rng.normal(size=(256, n))
                gram = x.T @ x / len(x)
                with np.testing.assert_raises(RuntimeError):
                    enc.encode(weights)
                with np.testing.assert_raises(ValueError):
                    enc.prepare_gram(np.zeros_like(gram))
                for samples in (None, 256):
                    factor = prepare_gram(gram, samples=samples)
                    enc.prepare_gram(gram, samples=samples)
                    expected = encode(dev, weights, table, factor)
                    got = enc.encode(weights)
                    print(n, rows, samples, np.count_nonzero((expected!=got).reshape(-1,18).any(1)),
                          "different blocks", flush=True)
                    np.testing.assert_array_equal(got, expected)
                with np.testing.assert_raises(ValueError):
                    enc.encode(np.full((1,n),np.nan,dtype="f4"))
                with np.testing.assert_raises(ValueError):
                    enc.encode(np.zeros((rows+1,n),dtype="f4"))
                with ThreadPoolExecutor(max_workers=1) as pool:
                    with np.testing.assert_raises(RuntimeError):
                        pool.submit(enc.close).result()
                with np.testing.assert_raises(RuntimeError):
                    enc.encode(np.full((1,n),1e10,dtype="f4"))
                np.testing.assert_array_equal(enc.encode(weights), expected)
                with np.testing.assert_raises(ValueError):
                    enc.prepare_gram(np.diag([-10.] + [1.]*(n-1)))
                with np.testing.assert_raises(RuntimeError):
                    enc.encode(weights)
            with np.testing.assert_raises(RuntimeError):
                enc.encode(weights)
        rng = np.random.default_rng(128)
        x = rng.standard_normal((128, 64))
        gram = x.T @ x / len(x)
        w = rng.standard_normal((65535, 64), dtype=np.float32)
        with HipEncoder(library, 64, len(w), table) as enc:
            enc.prepare_gram(gram)
            np.testing.assert_array_equal(enc.encode(w), encode(dev, w, table, prepare_gram(gram)))
            print("65535 independent blocks matched")
    finally:
        dev.close()


if __name__ == "__main__":
    run(*sys.argv[1:])
