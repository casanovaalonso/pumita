"""Verify closed paths and both decoder ABIs. Pass --dll to compare HIP bytes."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np

from check_rerank import path, rotation, reference
from hip_encoder import HipEncoder


def windows(symbols, circular):
    padded = np.pad(symbols, ((0, 0), (5, 0)), mode="wrap" if circular else "constant")
    return np.lib.stride_tricks.sliding_window_view(padded, 6, axis=1) @ (4**np.arange(5, -1, -1))


def check_decoder(decoder, packed, table):
    blocks = packed.reshape(-1, 18)
    symbols = ((blocks[:, 2:, None] >> np.arange(0, 8, 2)) & 3).reshape(-1, 64)
    scales = blocks[:, :2].copy().view("<f2").astype("f")
    rows = len(blocks) // 2
    for circular in (False, True):
        fn = decoder.decode_circular_bank if circular else decoder.decode_bank
        fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_void_p]
        fn.restype = ct.c_int
        y = table[windows(symbols, circular)] * scales
        expected = (y.reshape(rows, 128) @ rotation(128)).astype("f")
        actual = np.empty_like(expected)
        if fn(blocks.ctypes.data, table.ctypes.data, rows, 128, actual.ctypes.data):
            raise AssertionError("Rejected valid blocks")
        np.testing.assert_array_equal(actual, expected)
        invalid = blocks.copy()
        invalid[-1, :2] = 0
        if not fn(invalid.ctypes.data, table.ctypes.data, rows, 128, actual.ctypes.data):
            raise AssertionError("Accepted zero scale")
    print("PASS reset and circular CPU decoders", len(blocks), "blocks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path)
    parser.add_argument("--decoder", type=Path)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(7633)
    table = rng.standard_normal(4096, dtype="f")
    table[0] = 0
    a = rng.standard_normal((2, 91, 128))
    grams = a.transpose(0, 2, 1) @ a
    weights = rng.integers(-32, 33, (2, 5, 128)).astype("f") / 16
    weights[:, 0] = 0
    if args.decoder:
        blocks = rng.integers(0, 256, (64, 18), dtype="u1")
        blocks[:, :2].view("<u2")[:, 0] = rng.integers(1, 0x7c00, len(blocks))
        decoder = ct.CDLL(str(args.decoder.resolve()))
        check_decoder(decoder, blocks, table)

    # A unique zero-loss cycle with five nonzero trailing symbols.
    symbols = np.full((1, 64), 2)
    ids = path(np.ones(64, "f"), np.ones(64, "f"),
               np.tile(np.array([0, 0, 1, 0], "f"), 1024), 1., circular=True)
    np.testing.assert_array_equal(ids, windows(symbols, True)[0])
    expected, wins = reference(grams, weights, table, True, args.refine, circular=True)
    np.testing.assert_array_equal(expected[:, 0].reshape(-1, 18), np.tile([1]+[0]*17, (4, 1)))
    if args.decoder:
        check_decoder(decoder, expected, table)
    print("PASS circular CPU oracle, 20 blocks, refinement wins", wins)
    if args.dll:
        with HipEncoder(args.dll, 128, 5, table, batch_size=2, circular=True) as enc:
            if enc.lib.trellis_ablation() != (3 if args.refine else 1):
                raise AssertionError("Unexpected rerank/refine configuration")
            for scale in (1., 2.**106):
                enc.prepare_batch(grams * scale)
                np.testing.assert_array_equal(enc.encode_batch(weights), expected)
                np.testing.assert_array_equal(enc.encode_batch(weights), expected)
        print("PASS HIP vs CPU, 20 blocks plus 20 high-magnitude blocks, repeated")


if __name__ == "__main__":
    main()
