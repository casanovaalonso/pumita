"""Compare three experimental reset DLLs with an exhaustive CPU block encoder."""
import argparse
from pathlib import Path

import numpy as np

from hip_encoder import HipEncoder


def solve(x, d, levels, scale, start=0, end=None):
    """Keep 4096 costs and full parent IDs. Cast once per device FMA."""
    costs = np.full(4096, np.inf, "f")
    if start is None:
        costs[:1024] = 0
    else:
        costs[start] = 0
    states = np.arange(1024)
    parents = []
    scaled = float(scale) * levels.astype("d")
    for value, weight in zip(x, d):
        predecessors = costs.reshape(4, 1024)
        p = states + 1024 * predecessors.argmin(axis=0)
        parents.append(p)
        residual = (float(value) - scaled).astype("f")
        costs = ((residual * residual).astype("d") * weight + costs[p].repeat(4)).astype("f")
    # Resolve terminal ties by low ten bits first.
    if end is None:
        i = costs.reshape(4, 1024).T.argmin()
        state = i // 4 + 1024 * (i % 4)
    else:
        state = end + 1024 * costs[end::1024].argmin()
    ids = np.empty(64, int)
    for j in reversed(range(64)):
        ids[j] = state
        state = parents[j][state >> 2]
    return ids


def path(x, d, levels, scale, circular=False):
    if not circular:
        return solve(x, d, levels, scale)
    # Estimate the state before x[0] from a free pass beginning at x[32].
    warm = solve(np.roll(x, 32), np.roll(d, 32), levels, scale, start=None)
    pin = warm[31] & 1023
    ids = solve(x, d, levels, scale, start=pin, end=pin)
    if not np.array_equal(ids >> 2, np.roll(ids, 1) & 1023):
        raise AssertionError("Broken circular path")
    return ids


def fit(x, y, metric):
    a, b = x @ metric, y @ metric
    optimum = (a @ b) / (b @ b) if b.any() else 0.
    nearest = np.float16(np.clip(optimum, 2.**-24, 65504.))
    # Evaluate the residual itself, independently of the quadratic fit.
    bits = int(nearest.view("u2"))
    candidates = np.array([bits, max(1, bits-1), min(31743, bits+1)], "u2").view("f2")
    residuals = (x - candidates.astype("d")[:, None] * y) @ metric
    losses = np.sum(residuals**2, axis=1)
    i = losses.argmin()
    return losses[i], candidates[i]


def block(x, lower, table, rank, refine, circular=False):
    norms = (lower**2).sum(axis=1)
    d = (norms / norms.mean()).astype("f")
    metric = lower.astype("f").astype("d") if rank else np.diag(np.sqrt(d.astype("d")))
    energy = np.float32(0)
    for v in x:
        energy = np.float32(float(v)**2 + float(energy))
    trials = []
    for seed in np.array([.8, 1., 1.2], "f"):
        scale = np.sqrt(energy / np.float32(64)) * seed
        for iteration in range(1 + refine):
            ids = path(x, d, table, scale, circular)
            y = table[ids]
            loss, scale = fit(x, y, metric)
            trials.append((loss, scale, ids, y, iteration))
    _, scale, ids, y, iteration = min(trials, key=lambda t: t[0])
    codes = (ids & 3).reshape(16, 4) @ np.array([1, 4, 16, 64])
    payload = np.concatenate((np.array([scale], "<f2").view("u1"), codes.astype("u1")))
    return payload, y * np.float32(scale), iteration


def rotation(n):
    h = np.ones((1, 1))
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    signs = [(-1 if ((i*2654435761) ^ (i*i*2246822519)) & (1 << 31) else 1)
             for i in range(1, n+1)]
    return np.kron(np.eye(n//64), h)[:, np.arange(n).reshape(n//64, 64).T.ravel()] * signs / 8


def dot(x, matrix):
    result = np.zeros(64, "f")
    for value, row in zip(x, matrix):
        result = (float(value) * row.astype("d") + result).astype("f")
    return result


def reference(grams, weights, table, rank, refine, circular=False):
    # Two groups exercise both diagonal blocks, batch offsets and feedback.
    rotate = rotation(128)
    expected = np.empty((*weights.shape[:2], 36), "u1")
    wins = 0
    for gram, w, out in zip(grams, weights, expected):
        h = rotate @ gram @ rotate.T
        lower = np.linalg.cholesky(h + .05 * h.diagonal().mean() * np.eye(128))
        inverse = np.linalg.inv(lower[:64, :64]).astype("f")
        for row, packed in zip((w @ rotate.T).astype("f"), out):
            packed[18:], q, won = block(row[64:], lower[64:, 64:], table, rank, refine, circular)
            wins += won
            feedback = dot(row[64:] - q, lower[64:, :64].astype("f"))
            x = row[:64] + dot(feedback, inverse)
            packed[:18], _, won = block(x, lower[:64, :64], table, rank, refine, circular)
            wins += won
    if refine and not 0 < wins < expected.shape[0] * (expected.shape[1]-1) * 2:
        raise AssertionError("Fixture must exercise both passes as winners")
    return expected, wins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path, nargs="*")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if len(args.dll) != (0 if args.cpu_only else 3):
        parser.error("Provide rank, refine and combined DLLs in order or --cpu-only")
    rng = np.random.default_rng(7633)
    table = rng.standard_normal(4096, dtype="f")
    table[0] = 0  # Zero rows should stay exactly zero even after feedback.
    a = rng.standard_normal((2, 91, 128))
    grams = a.transpose(0, 2, 1) @ a
    weights = rng.integers(-32, 33, (2, 5, 128)).astype("f") / 16
    weights[:, 0] = 0
    for mode in (1, 2, 3):
        expected, wins = reference(grams, weights, table, bool(mode & 1), bool(mode & 2))
        if mode & 1:
            # Scale L by 2**53. Finite block losses exceed the old 1e30
            # cutoff, while a binary rescaling leaves fitted paths intact.
            large = grams * 2.**106
            scaled, _ = reference(large, weights, table, True, bool(mode & 2))
            np.testing.assert_array_equal(scaled, expected)
        np.testing.assert_array_equal(expected[:, 0, :].reshape(-1, 18),
                                      np.tile([1] + [0]*17, (4, 1)))
        if not args.cpu_only:
            with HipEncoder(args.dll[mode-1], 128, 5, table, batch_size=2) as enc:
                if enc.search_mode != 1 or enc.lib.trellis_ablation() != mode:
                    raise AssertionError(f"Wrong DLL for mode {mode}")
                enc.prepare_batch(grams)
                actual = enc.encode_batch(weights)
                np.testing.assert_array_equal(actual, enc.encode_batch(weights))
                np.testing.assert_array_equal(actual, expected)
                if mode & 1:
                    enc.prepare_batch(large)
                    np.testing.assert_array_equal(enc.encode_batch(weights), scaled)
        print("PASS", "CPU" if args.cpu_only else "HIP vs CPU", "mode", mode,
              "20 blocks, second pass wins", wins,
              "+ 20 high-magnitude blocks" if mode & 1 else "")


if __name__ == "__main__":
    main()
