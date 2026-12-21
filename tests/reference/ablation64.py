"""M05 CPU-only synthetic diagnostic. No model checkpoints or documents."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from dispatch import beam_cpu
from fisher64 import log_probs
from trellis import LEVEL_HASH, decode, inverse, read_levels, transform

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from quant_amd.candidates import CandidateUnit
from quant_amd.ablation import build_families, evaluate
from qwen3_trellis import LLAMA_SOURCE

TRIPLES = tuple(product(range(4), repeat=3))
SEEDS = (11, 29, 47)
RANK = 8
SIGNS = (1, -1, 1)


@dataclass(frozen=True)
class Network:
    matrices: np.ndarray
    head: np.ndarray
    rows: tuple
    fit: np.ndarray
    dev: np.ndarray


def fixture(seed):
    """Fixed dyadic weights fit BF16 exactly, each seed varies rows and inputs."""
    rng = np.random.default_rng(20261221)
    matrices = rng.integers(-27, 28, size=(3, 64, 64)) / 128.
    head = rng.integers(-27, 28, size=(5, 64)) / 128.
    inputs = np.random.default_rng(seed).standard_normal((2, 64, 64))
    return Network(matrices, head, (seed, seed, 63-seed), *inputs)


def forward(net, x, error):
    """Perturb only the three selected rows, converting Q−W back from H64."""
    weights = net.matrices.copy()
    weights[np.arange(3), net.rows] += inverse(error.reshape(3, 64))
    gate, up, down = weights
    a = x @ gate.T
    return ((a / (1 + np.exp(-a)) * (x @ up.T)) @ down.T) @ net.head.T


def linearize(net, x):
    """Analytic teacher Jacobian and probability-weighted log-score rows."""
    gate, up, down = net.matrices
    i, _, o = net.rows
    a, b = x @ gate.T, x @ up.T
    sigmoid = 1 / (1 + np.exp(-a))
    silu = a * sigmoid
    hidden = silu * b
    z = (hidden @ down.T) @ net.head.T
    tx, th = transform(x), transform(hidden)
    via_hidden = net.head @ down[:, i]
    slope = b[:, i] * sigmoid[:, i] * (1 + a[:, i] * (1 - sigmoid[:, i]))
    dg = np.einsum("ni,n,v->nvi", tx, slope, via_hidden)
    du = np.einsum("ni,n,v->nvi", tx, silu[:, i], via_hidden)
    dd = np.einsum("ni,v->nvi", th, net.head[:, o])
    j = np.concatenate((dg, du, dd), axis=2)
    p = np.exp(log_probs(z))[..., None]
    scores = (j - (p * j).sum(axis=1, keepdims=True)) * np.sqrt(p / len(x))
    return z, j, scores.reshape(-1, 192), np.hstack((tx, tx, th))


def kl(teacher, student):
    p, q = log_probs(teacher), log_probs(student)
    return float(np.mean(np.sum(np.exp(p) * (p - q), axis=1)))


def spearman(x, y):
    """Pearson correlation of average ranks, undefined for a constant vector."""
    def centered(a):
        _, indices, counts = np.unique(a, return_inverse=True, return_counts=True)
        mid = np.cumsum(counts) - .5 * counts
        return mid[indices] - len(a) / 2

    a, b = centered(x), centered(y)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / denom) if denom else None


def summary(costs, losses, winner):
    ds, dk = costs - costs[0], losses - losses[0]
    # Keep duplicate slots in enumeration. Exclude zero KL changes from sign trials.
    trials = np.abs(dk) > 1e-12
    return dict(delta_s=float(ds[winner]), delta_kl=float(dk[winner]),
                selected_kl=float(losses[winner]), regret=float(losses[winner] - losses.min()),
                sign_matches=int(np.count_nonzero(np.sign(ds[trials]) == np.sign(dk[trials]))),
                sign_trials=int(trials.sum()), spearman=spearman(ds[1:], dk[1:]),
                mean_abs_delta_error=float(np.mean(np.abs(ds[1:] - dk[1:]))))


def make_banks(net, g, activations, seed):
    table = read_levels((LLAMA_SOURCE / "ggml/src/trellis2-table.inc").read_bytes())
    rows = net.matrices[np.arange(3), net.rows]
    w = transform(rows)
    diagonal = np.ones(64, dtype="<f4")
    original = beam_cpu(w, diagonal, table)
    unit = CandidateUnit(tuple(torch.tensor(a, dtype=torch.bfloat16) for a in rows),
                         (0, 0, 0), original, np.tile(diagonal, (3, 1)), table, RANK)
    banks = build_families(unit, g, activations, seed)
    for bank in banks.values():
        np.testing.assert_array_equal(bank.codes[:, 0], original)
        q = decode(bank.codes.reshape(-1, 18), table)[2].reshape(3, 4, 64)
        np.testing.assert_array_equal(bank.errors, q - w[:, None])
    return banks


def bank_losses(net, bank, teacher):
    errors = bank.errors[np.arange(3), np.array(TRIPLES)].reshape(64, 192)
    results = dict(sha256=hashlib.sha256(bank.codes.tobytes()).hexdigest(),
                   unique=bank.unique_counts)
    for name, x in (("fit", net.fit), ("dev", net.dev)):
        results[name] = [kl(teacher[name], forward(net, x, e)) for e in errors]
    return results


def study(seed):
    net = fixture(seed)
    z, _, g, activations = linearize(net, net.fit)
    teacher = dict(fit=z, dev=forward(net, net.dev, np.zeros(192)))
    banks = make_banks(net, g, activations, seed)
    losses = {name: bank_losses(net, b, teacher) for name, b in banks.items()}
    original = {name: losses["direct"][name][0] for name in teacher}
    families = dict(A="direct", B="direct", C="direct", D="predictive", E="predictive",
                    PERM="predictive", RND="random", X="activation")
    runs = evaluate(banks, g, RANK, SIGNS,
                    mask_hash=hashlib.sha256(bytes(net.rows)).hexdigest(),
                    prefix_hash=hashlib.sha256(net.fit.astype("<f8").tobytes()).hexdigest())
    results = {}
    for arm, run in runs.items():
        name = families[arm]
        winner = TRIPLES.index(run.indices)
        results[arm] = dict(asdict(run), bank=name, winner=winner)
        for split in teacher:
            results[arm][split] = summary(np.array(run.costs), np.array(losses[name][split]), winner)
    # Does adding the predicted cross term explain the residual left by D?
    d, e = (np.array(results[k]["costs"]) for k in ("D", "E"))
    residual = {}
    for split in teacher:
        observed = np.array(losses["predictive"][split])
        residual[split] = summary(e - d, observed - d, results["E"]["winner"])
        for key in ("regret", "selected_kl", "delta_kl", "delta_s"):
            del residual[split][key]
    return dict(seed=seed, rows=net.rows, original=original, banks=losses,
                arms=results, cross_vs_kl_residual=residual)


def aggregate(runs, split):
    rows = {}
    for arm in runs[0]["arms"]:
        obs = [r["arms"][arm][split] for r in runs]
        means = {k: float(np.mean([v[k] for v in obs]))
                 for k in ("delta_kl", "regret", "mean_abs_delta_error")}
        defined = [v["spearman"] for v in obs if v["spearman"] is not None]
        means.update(spearman=float(np.mean(defined)) if defined else None,
                     spearman_defined=len(defined))
        rows[arm] = dict(**means, sign_matches=sum(v["sign_matches"] for v in obs),
                         sign_trials=sum(v["sign_trials"] for v in obs))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = [study(seed) for seed in SEEDS]
    report = dict(scope="Synthetic SwiGLU FFN only. No inference about Qwen3-8B.",
                  numpy_version=np.__version__, openblas_num_threads=os.getenv("OPENBLAS_NUM_THREADS"),
                  weight_seed=20261221, weight_dtype="exact BF16 values, FP64 arithmetic",
                  table_sha256=LEVEL_HASH, labels=5, fit_size=64, dev_size=64,
                  original="CPU beam, fixed unit diagonal", rank=RANK, signs=SIGNS,
                  triples=TRIPLES, runs=runs,
                  means={split: aggregate(runs, split) for split in ("fit", "dev")})
    data = json.dumps(report, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(data + "\n")
    print(json.dumps(report["means"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
