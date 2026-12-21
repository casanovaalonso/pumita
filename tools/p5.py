"""Calibration-only coordinate search of a routed mixture residual."""

from collections import defaultdict
from itertools import combinations
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np

import torch


@dataclass(frozen=True)
class ErrorFile:
    """Short-lived disk-backed errors. Sweep rollback keeps only file handles."""
    path: Path
    shape: tuple
    dtype: torch.dtype

    @classmethod
    def store(cls, path, tensor):
        tensor.detach().contiguous().numpy().tofile(path)
        return cls(path,tuple(tensor.shape),tensor.dtype)

    def load(self):
        dtype = torch.empty((),dtype=self.dtype).numpy().dtype
        return torch.from_numpy(np.fromfile(self.path,dtype=dtype)).view(self.shape)


def _read(item):
    return item.load() if isinstance(item, ErrorFile) else item


def _check_routes(ids, g):
    if (ids.ndim != 2 or ids.shape != g.shape or ids.is_floating_point()
            or ids.is_complex() or ids.dtype == torch.bool or not g.is_floating_point()
            or ids.device.type != "cpu" or g.device.type != "cpu"):
        raise ValueError("Expected matching integer routes and floating CPU coefficients")
    if not torch.isfinite(g).all() or bool((ids < 0).any()) or bool((g < 0).any()):
        raise ValueError("Routes must be nonnegative and coefficients must be finite")
    ordered = ids.sort(dim=1).values
    if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
        raise ValueError("Duplicate expert in a token route")


def coactivation_stats(ids, g, documents):
    """Report occurrence counts, coefficient-product sums and distinct documents by pair."""
    _check_routes(ids, g)
    if len(documents) != len(ids):
        raise ValueError("Expected one document identifier per token")
    counts = defaultdict(int)
    weights = defaultdict(float)
    distinct = defaultdict(set)
    for route, coeffs, document in zip(ids.tolist(), g.tolist(), documents):
        for (i, gi), (j, gj) in combinations(sorted(zip(route, coeffs)), 2):
            pair = i, j
            counts[pair] += 1
            weights[pair] += gi * gj
            distinct[pair].add(document)
    return {
        pair: {"count": counts[pair], "weight_sum": weights[pair],
               "documents": len(distinct[pair])}
        for pair in sorted(counts)
    }


def _energy(tensor):
    return float(tensor.square().sum(dtype=torch.float64))


def _summary(residual, diagonal, baseline):
    mixture = _energy(residual)
    diagonal_sum = sum(diagonal.values())
    damage = [diagonal[i] / cost - 1 if cost else 0.0 for i, cost in baseline.items()]
    return {
        "mixture": mixture,
        "diagonal": diagonal_sum,
        "cross": mixture - diagonal_sum,
        "individual_damage_p95": float(torch.tensor(damage, dtype=torch.float64).quantile(.95))
        if damage else 0.0,
    }


@torch.no_grad()
def compensate(ids, g, errors, propose, *, penalty=0.1, margin=0.1, sweeps=1,
               reverse=False, block_loss=None, scratch=None, row_loss=None):
    """Minimize mixture SSE plus penalty times weighted per-expert SSE.

    Every routed expert needs a baseline tensor with one row per occurrence in
    token order. Keep choices at None for inactive or unchanged experts.
    propose receives the current mixture residual, including the expert's own
    contribution, on its token rows. Inputs are read-only for callbacks.
    A nonfinite or increased block loss rolls back the entire sweep.
    With row_loss, rank by the exact projected cost on affected tokens.
    The margin still limits individual damage and the proposal can use penalty.
    """
    _check_routes(ids, g)
    if (not math.isfinite(penalty) or not math.isfinite(margin)
            or penalty < 0 or margin < 0 or not isinstance(sweeps, int) or sweeps < 0):
        raise ValueError("Expected finite nonnegative penalty and margin and nonnegative sweeps")

    experts = ids.unique().tolist()
    missing = set(experts) - errors.keys()
    if missing:
        raise ValueError(f"Missing baseline errors for routed experts: {sorted(missing)}")
    choices = dict.fromkeys(errors)
    if experts and len(errors[experts[0]].shape) != 2:
        raise ValueError(f"Invalid baseline errors for expert {experts[0]}")
    latent = errors[experts[0]].shape[-1] if experts else 0
    dtype = torch.float64 if g.dtype == torch.float64 or any(
        errors[i].dtype == torch.float64 for i in experts) else torch.float32
    routes = {}
    current = {}
    for expert in experts:
        tokens, slots = (ids == expert).nonzero(as_tuple=True)
        error = _read(errors[expert])
        if (error.shape != (len(tokens), latent) or error.device.type != "cpu"
                or not error.is_floating_point() or not torch.isfinite(error).all()):
            raise ValueError(f"Invalid baseline errors for expert {expert}")
        routes[expert] = tokens, g[tokens, slots].to(dtype)[:, None]
        current[expert] = errors[expert] if isinstance(errors[expert],ErrorFile) else error.to(dtype)

    def active(i):
        return _read(current[i]).to(dtype)

    def rebuild():
        rebuilt = torch.zeros((len(ids), latent), dtype=dtype)
        for expert, (tokens, weight) in routes.items():
            rebuilt[tokens] += weight * active(expert)
        return rebuilt

    baseline = {i: _energy(weight * active(i)) for i, (_, weight) in routes.items()}
    diagonal = baseline.copy()
    residual = rebuild()
    before = _summary(residual, diagonal, baseline)
    if not all(map(math.isfinite, (*baseline.values(), before["mixture"]))):
        raise ValueError("Baseline energy must be finite")
    initial_block = float(block_loss(residual)) if block_loss is not None else None
    if initial_block is not None and not math.isfinite(initial_block):
        raise ValueError("Baseline block loss must be finite")
    retained_block = initial_block
    accepted = attempted = rollbacks = 0

    order = reversed(experts) if reverse else iter(experts)
    order = [expert for expert in order if bool(routes[expert][1].any())]
    for sweep in range(sweeps):
        previous_errors, previous_choices, previous_diagonal = (
            current.copy(), choices.copy(), diagonal.copy())
        accepted_this_sweep = 0
        for expert in order:
            tokens, weight = routes[expert]
            on_rows = residual[tokens]
            old = active(expert)
            others = on_rows - weight * old
            best_score = (_energy(on_rows) + penalty * diagonal[expert] if row_loss is None
                          else row_loss(tokens, on_rows))
            if not math.isfinite(best_score):
                raise ValueError("Nonfinite row loss")
            best = None
            for choice, proposed in propose(expert, on_rows, old, choices[expert]):
                attempted += 1
                if (proposed.shape != old.shape or proposed.device.type != "cpu"
                        or not proposed.is_floating_point()):
                    raise ValueError(f"Invalid candidate errors for expert {expert}")
                candidate = proposed.to(dtype)
                contribution = weight * candidate
                individual = _energy(contribution)
                if not math.isfinite(individual) or individual > baseline[expert] * (1 + margin):
                    continue
                new_residual = others + contribution
                score = (_energy(new_residual) + penalty * individual if row_loss is None
                         else row_loss(tokens, new_residual))
                if math.isfinite(score) and score < best_score:
                    best_score = score
                    best = choice, candidate.clone(), individual, new_residual
            if best is not None:
                choices[expert], current[expert], diagonal[expert], residual[tokens] = best
                if scratch is not None:
                    current[expert] = ErrorFile.store(scratch/f'{sweep}-{expert}.raw',current[expert])
                accepted_this_sweep += 1

        # Refresh the incremental sum each sweep before evaluating the full block.
        residual = rebuild()
        if block_loss is not None:
            measured = float(block_loss(residual))
            if not math.isfinite(measured) or measured > retained_block:
                current, choices, diagonal = previous_errors, previous_choices, previous_diagonal
                residual = rebuild()
                rollbacks += 1
                continue
            retained_block = measured
        accepted += accepted_this_sweep

    return choices, {
        "before": before,
        "after": _summary(residual, diagonal, baseline),
        "accepted": accepted,
        "proposals": attempted,
        "rolled_back_sweeps": rollbacks,
        "block_before": initial_block,
        "block_after": retained_block,
    }
