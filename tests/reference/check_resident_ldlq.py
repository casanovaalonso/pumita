"""Exercise the experimental path on small matrices with dense feedback."""
import sys
import numpy as np
from qwen3_trellis import init_device, levels
from quant_amd.gguf_encoder import prepare_gram, encode, encode_resident


def main(dll, gpu="AMD Radeon RX 9070 XT"):
    device = init_device(gpu, dll=dll)
    table = levels()
    cases = [(1,64), (63,128), (64,192), (65,512), (193,576),
             (128,768), (127,1024), (257,1536), (64,2048), (17,3072), (512,640)]
    try:
        for i, (rows, cols) in enumerate(cases):
            rng = np.random.default_rng(42+i)
            w = rng.standard_normal((rows,cols),dtype=np.float32)
            if rows > 1:
                w[0] = 0
            if i == 10:
                w *= np.geomspace(0.001, 3.0, cols)
            x = rng.normal(size=(512,cols))
            factor = prepare_gram(x.T @ x / len(x))
            ref = encode(device, w, table, factor)
            actual = encode_resident(device, w, table, factor)
            count = np.count_nonzero(np.any((actual!=ref).reshape(-1,18),axis=1))
            print(rows,cols,count,flush=True)
            np.testing.assert_array_equal(actual,ref)
    finally:
        device.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
