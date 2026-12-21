"""M05 CPU controls for one H64 gate/up/down unit. A0 has no search."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from itertools import product
import re
from types import MappingProxyType

import numpy as np

from .candidates import CandidateBank, build_bank
from .curvature import factor, score
from .rerank import select


_FAMILY = {
    "A": "direct", "B": "direct", "C": "direct",
    "D": "predictive", "E": "predictive", "PERM": "predictive",
    "RND": "random", "X": "activation",
}
_BLOCKS = np.kron(np.eye(3), np.ones((64, 64)))
_TRIPLES = tuple(product(range(4), repeat=3))


def _gram(g):
    # Copy one triangle to remove any BLAS tiling asymmetry.
    upper = np.triu(g.T @ g)
    return upper + np.triu(upper, 1).T


def metrics(g, rank, signs):
    """Build the eight selectors. Rows of G are already divided by sqrt(N)."""
    g = np.asarray_chkfinite(g, dtype=np.float64)
    if g.ndim != 2 or not len(g) or g.shape[1] != 192:
        raise ValueError("expected a nonempty N by 192 gradient matrix")
    if not g.any():
        raise ValueError("no_signal_keep_Q")
    if (len(signs) != 3 or any(isinstance(s, (bool, np.bool_)) or s not in (-1, 1)
                               for s in signs) or len(set(signs)) == 1):
        raise ValueError("PERM needs three nonconstant projection signs")
    if (isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer))
            or not 0 <= rank <= 64 or rank >= np.linalg.matrix_rank(g)):
        raise ValueError("rank must be below the numerical rank of G and fit a block")
    with np.errstate(over="raise", invalid="raise"):
        f = _gram(g)
        b, residual = factor(g, rank)
        r = _gram(b) + np.diag(residual)
        if not np.isfinite(r).all() or not np.isfinite(f).all() or not f.diagonal().any():
            raise FloatingPointError("Gram matrix outside FP64 range")
        # Make diagonal equality exact after FP64 SVD and residual rounding.
        np.fill_diagonal(r, f.diagonal())
        block = r * _BLOCKS
        s = np.repeat(signs, 64)
        result = dict(A=np.diag(f.diagonal()), B=f * _BLOCKS, C=block, D=block,
                      E=r, RND=block, X=block, PERM=r * np.outer(s, s))
    for matrix in result.values():
        matrix.flags.writeable = False
    return result


@dataclass(frozen=True)
class Run:
    indices: tuple[int, int, int]
    cost: float
    delta_s: float
    cross: float
    error_norm: float
    changed_weights: int
    unique_counts: tuple[int, int, int]
    costs: tuple[float, ...]
    rank: int
    bank_hash: str
    metric_hash: str
    original_hash: str
    scale_hash: str
    gradient_hash: str
    activation_hash: str
    seed: int
    mask_hash: str
    prefix_hash: str
    evaluations: int = 64
    candidate_count: int = 4


def _digest(*arrays):
    # Shapes are fixed by the schema except the row count in G (width 192).
    digest = sha256()
    for array in arrays:
        digest.update(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())
    return digest.hexdigest()


def _check_hash(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected lowercase SHA-256 digest")


@dataclass(frozen=True, init=False)
class _Families(Mapping):
    """Only construct from generation inputs. Never accept preassigned banks."""
    _banks: Mapping
    gradient_hash: str
    activation_hash: str
    seed: int
    rank: int

    def __init__(self, unit, g, activations, seed, device, on_search):
        if (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))
                or seed < 0):
            raise ValueError("expected a nonnegative seed")
        gradients, inputs = (np.array(value, dtype="<f8", copy=True)
                             for value in (g, activations))
        for array in (gradients, inputs):
            if (array.ndim != 2 or not len(array) or array.shape[1] != 192
                    or not np.isfinite(array).all()):
                raise ValueError("expected finite N by 192 coordinates")
            array.flags.writeable = False
        if np.array_equal(gradients, inputs):
            raise ValueError("X requires activation inputs distinct from gradients")
        object.__setattr__(self, "gradient_hash", _digest(gradients))
        object.__setattr__(self, "activation_hash", _digest(inputs))
        object.__setattr__(self, "seed", int(seed))
        object.__setattr__(self, "rank", int(unit.rank))
        banks = {
            name: build_bank(unit, source, mode, self.seed, device=device,
                             on_search=partial(on_search, name) if on_search is not None else None)
            for name, source, mode in (
                ("direct", gradients, "direct"), ("predictive", gradients, "projected"),
                ("random", gradients, "random"), ("activation", inputs, "projected"))
        }
        object.__setattr__(self, "_banks", MappingProxyType(banks))

    def __getitem__(self, name):
        return self._banks[name]

    def __len__(self):
        return len(self._banks)

    def __iter__(self):
        return iter(self._banks)


def build_families(unit, g, activations, seed, *, device=None, on_search=None):
    """Bind all four banks to one unit and seed before any selection.

    The caller owns provenance of the arrays and their correspondence to the
    declared prefixes. Activation rows may outnumber gradient samples.
    on_search(family, block, proposals) receives 54 bytes at the encoder
    boundary, or None for a fallback. D, E and PERM share one such log.
    """
    return _Families(unit, g, activations, seed, device, on_search)


def audit(runs):
    """Check comparability of one unit's eight records, not data provenance."""
    if set(runs) != set(_FAMILY):
        raise ValueError("expected all eight search arms")
    for arm, run in runs.items():
        for key in ("mask_hash", "prefix_hash", "gradient_hash", "scale_hash",
                    "original_hash", "bank_hash", "metric_hash", "activation_hash"):
            _check_hash(getattr(run, key))
        if (any(type(n) is not int for n in (run.seed, run.rank, run.changed_weights,
                run.candidate_count, run.evaluations, *run.unique_counts, *run.indices))
                or run.seed < 0 or not 0 <= run.rank <= 64
                or run.activation_hash == run.gradient_hash
                or not 0 <= run.changed_weights <= 192 or run.error_norm < 0
                or not np.isfinite([run.cost, run.cross, run.delta_s, run.error_norm]).all()
                or run.candidate_count != 4 or run.evaluations != 64 or len(run.costs) != 64
                or len(run.unique_counts) != 3 or not all(1 <= n <= 4 for n in run.unique_counts)
                or not np.isfinite(run.costs).all()
                or run.indices != _TRIPLES[int(np.argmin(run.costs))]):
            raise ValueError("candidate budget or exhaustive winner mismatch")
        if (run.cost != min(run.costs) or run.delta_s != run.cost - run.costs[0]
                or (run.indices == (0, 0, 0) and run.changed_weights)
                or (arm not in ("E", "PERM") and run.cross != 0)):
            raise ValueError("incoherent winner record")
    for key in ("mask_hash", "prefix_hash", "gradient_hash", "scale_hash", "original_hash",
                "rank", "seed", "activation_hash"):
        if len({getattr(run, key) for run in runs.values()}) != 1:
            raise ValueError(f"unmatched {key}")
    for arms in (("A", "B", "C"), ("D", "E", "PERM")):
        if len({(runs[a].bank_hash, runs[a].unique_counts) for a in arms}) != 1:
            raise ValueError("unmatched banks")
    if len({runs[a].metric_hash for a in ("C", "D", "X", "RND")}) != 1:
        raise ValueError("unmatched block metrics")
    for arm in ("E", "PERM"):
        run = runs[arm]
        # Replay D at this arm's winner, not at D's own optimum.
        individual = runs["D"].costs[_TRIPLES.index(run.indices)]
        if run.cross != run.cost - individual:
            raise ValueError("cross term disagrees with the matched diagonal blocks")


def _check_banks(banks, rank, g):
    if (type(banks) is not _Families or banks.rank != rank
            or banks.gradient_hash != _digest(g)):
        raise ValueError("expected build_families with the same rank and gradients")
    reference = banks["direct"]
    if not isinstance(reference, CandidateBank):
        raise ValueError("expected direct CandidateBank")
    for name, bank in banks.items():
        if not isinstance(bank, CandidateBank) or bank.codes.flags.writeable or bank.errors.flags.writeable:
            raise ValueError("expected immutable CandidateBank")
        if (not np.array_equal(bank.codes[:, 0], reference.codes[:, 0])
                or not np.array_equal(bank.errors[:, 0], reference.errors[:, 0])):
            raise ValueError("different original codes, scales or errors")
        # A rank-deficient activation or predictive block cannot be compared
        # to a random projection removing more directions.
        expected = tuple(0 if name == "direct" or np.linalg.norm(e) <= 1e-12 else rank
                         for e in bank.errors[:, 0])
        if bank.removed_ranks != expected:
            raise ValueError(f"{name} removed ranks differ from the matched budget")
        if name == "predictive":
            for i, count in enumerate(expected):
                if count and np.linalg.matrix_rank(g[:, 64*i:64*(i+1)]) < count:
                    raise ValueError("predictive block has insufficient numerical rank")


def evaluate(banks, g, rank, signs, *, mask_hash, prefix_hash):
    """Evaluate one shared calibration draw. Inputs bind all arms by construction.

    The caller supplies digests of the frozen mask and ordered prefix manifest.
    Numbers of evaluations count distinct tuple positions, including duplicates.
    The independent replay of those same positions adds no search candidates.
    """
    _check_hash(mask_hash)
    _check_hash(prefix_hash)
    g = np.array(g, dtype=np.float64, copy=True)
    matrices = metrics(g, rank, signs)
    _check_banks(banks, rank, g)
    gradient_hash = _digest(g)
    runs = {}
    for arm, name in _FAMILY.items():
        bank, matrix = banks[name], matrices[arm]
        indices, cost, cross = select(bank, matrix)
        costs = tuple(score(bank.errors[range(3), ix].ravel(), matrix) for ix in _TRIPLES)
        winner = int(np.argmin(costs))
        error = bank.errors[range(3), indices].ravel()
        # The scalar and batched CPU reductions may round differently. Never
        # accept an index mismatch even if the corresponding costs are close.
        bound = np.abs(error) @ np.abs(matrix) @ np.abs(error)
        tol = 192 * np.finfo(float).eps * bound
        if (indices != _TRIPLES[winner] or not np.isfinite([bound, cost, cross]).all()
                or abs(cost - costs[winner]) > tol):
            raise ArithmeticError(f"{arm} disagrees with exhaustive score oracle")
        if arm in ("E", "PERM"):
            # Compare the direct off-diagonal reduction with the difference of
            # two scalar quadratic forms evaluated at exactly the same triple.
            # Under cancellation the rounded costs are not a forward-error
            # scale. Each contraction has two dot products of length <=192.
            # |e|ᵀ|R||e| also bounds the block part and the off-diagonal part.
            # Four times the single-form allowance covers all three reductions
            # and the subtraction. No tolerance is used to choose the winner.
            difference = costs[winner] - runs["D"].costs[winner]
            if not np.isfinite(difference) or abs(cross - difference) > 4 * tol:
                raise ArithmeticError(f"{arm} cross term disagrees with the matched diagonal blocks")
            # Persist the exact difference of the two published FP64 costs so
            # audit() can verify the identity without the original operands.
            cross = difference
        runs[arm] = Run(
            indices=indices, cost=costs[winner], delta_s=costs[winner] - costs[0], cross=cross,
            error_norm=float(np.linalg.norm(error)), changed_weights=bank.changed_weights(indices),
            unique_counts=bank.unique_counts, costs=costs, rank=int(rank),
            bank_hash=_digest(bank.codes, bank.errors), metric_hash=_digest(matrix),
            original_hash=_digest(bank.codes[:, 0], bank.errors[:, 0]),
            scale_hash=_digest(bank.codes[:, 0, :2]), gradient_hash=gradient_hash,
            seed=banks.seed, activation_hash=banks.activation_hash,
            mask_hash=mask_hash, prefix_hash=prefix_hash,
        )
    audit(runs)
    return runs
