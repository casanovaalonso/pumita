"""CPU checks for the benchmark-only output transform."""

import numpy as np

from output_rotation import inverse, rotate


def main():
    hadamard = np.array(
        [[(-1) ** ((i & j).bit_count()) for j in range(128)] for i in range(128)],
        dtype=np.float64,
    ) / np.sqrt(128)
    bits = f"{0xD6E8FEB86659FD93A5A3564E27F8862B:0128b}"[::-1]
    signs = np.array([1 if bit == "0" else -1 for bit in bits])
    basis = hadamard * signs
    np.testing.assert_allclose(basis.T @ basis, np.eye(128), atol=1e-14)
    np.testing.assert_allclose(rotate(np.eye(128, dtype=np.float32)), basis, atol=1e-8)
    np.testing.assert_allclose(inverse(np.eye(128, dtype=np.float32)), basis.T, atol=1e-8)

    rng = np.random.default_rng(907)
    for shape in ((384, 19), (3, 384, 19)):
        weights = rng.standard_normal(shape, dtype=np.float32)
        original = weights.copy()
        blocks = weights.reshape(-1, 128, shape[-1]).astype(np.float64)
        for fn, matrix in ((rotate, basis), (inverse, basis.T)):
            got = fn(weights)
            assert got.shape == weights.shape and got.dtype == np.float32
            assert got.flags.c_contiguous
            np.testing.assert_allclose(got, (matrix @ blocks).reshape(shape), atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(weights, original)
        np.testing.assert_allclose(inverse(rotate(weights)), weights, atol=1e-6, rtol=1e-6)

        gate, up = np.split(weights, [128], axis=-2)
        gate, up = np.ascontiguousarray(gate), np.ascontiguousarray(up)
        for fn in (rotate, inverse):
            separate = np.concatenate((fn(gate), fn(up)), axis=-2)
            np.testing.assert_array_equal(fn(weights), separate)

    print("Output rotation checks passed")


if __name__ == "__main__":
    main()
