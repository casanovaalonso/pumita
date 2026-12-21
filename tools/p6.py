"""P6 fixed-grid W1 search using exact nonlinear block losses."""
import math

import torch

if __package__:
    from .amd_q2 import activation
else:
    from amd_q2 import activation


def _energy(values):
    return values.square().sum().item()


@torch.inference_mode()
def diagnostics(w2, effective_w2, hidden, quantized_hidden, *, svd=False, rtol=None):
    """Energies are summed over tokens. SVD is optional for small fixtures."""
    delta = quantized_hidden - hidden
    visible = delta @ effective_w2.T
    w2_error = hidden @ (effective_w2 - w2).T
    reference = hidden @ w2.T
    block = quantized_hidden @ effective_w2.T - reference
    result = {
        "hidden_energy": _energy(delta),
        "original_visible_energy": _energy(delta @ w2.T),
        "visible_energy": _energy(visible),
        "w2_error_energy": _energy(w2_error),
        "interaction": (2 * visible * w2_error).sum().item(),
        "block_energy": _energy(block),
        "reference_energy": _energy(reference),
    }
    if svd:
        _, singular, vh = torch.linalg.svd(effective_w2, full_matrices=False)
        if rtol is None:
            rtol = max(effective_w2.shape) * torch.finfo(effective_w2.dtype).eps
        threshold = rtol * singular.max().item()
        basis = vh[singular > threshold]
        coordinates = delta @ basis.T
        invisible = delta - coordinates @ basis
        result.update(
            rank=len(basis),
            nullity=effective_w2.size(1) - len(basis),
            rank_threshold=threshold,
            projected_visible_energy=_energy(coordinates),
            projected_invisible_energy=_energy(invisible),
            projected_invisible_output_energy=_energy(invisible @ effective_w2.T),
        )
    return result


def _activation_stats(reference, preactivation):
    changed = (reference > 0) != (preactivation > 0)
    near_zero = reference.abs() <= 0.25
    saturated = (preactivation / 16).tanh().abs() >= 0.99
    return {
        "gate_changes": changed.sum().item(),
        "near_zero": near_zero.sum().item(),
        "near_zero_gate_changes": (changed & near_zero).sum().item(),
        "saturated": saturated.sum().item(),
        "activation_count": preactivation.numel(),
    }


def _candidates(x, x_energy, pre, reference, codes, scales, direction):
    """Shortlist one legal coordinate per row by preactivation fidelity."""
    step = 2 * direction * scales
    if reference is None:
        gain = step.square() * x_energy
    else:
        correlation = (reference - pre).T @ x
        gain = step * (2 * correlation - step * x_energy)
    legal = codes < 3 if direction > 0 else codes > 0
    gain.masked_fill_(~legal, -torch.inf)
    best, cols = gain.max(dim=1)
    rows = torch.where(best.isfinite())[0]
    cols = cols[rows]
    values = (2 * (codes[rows, cols] + direction) - 3) * scales[rows, cols]
    return rows, cols, values


def _candidate_delta(rows, cols, values, xr, q, pre, quantized_hidden):
    new_pre = pre.T[rows] + (values - q[rows, cols])[:, None] * xr.T[cols]
    return activation(new_pre) - quantized_hidden.T[rows]


# Limit each candidate-by-token temporary to about 4 MiB in float32 for
# calibration sets with at most this many tokens.
_SCORING_ELEMENTS = 1 << 20


def _score_candidates(rows, cols, values, xr, q, pre, quantized_hidden, linear, curvature):
    chunk_size = max(1, _SCORING_ELEMENTS // max(1, len(xr)))
    costs = []
    for start in range(0, len(rows), chunk_size):
        batch = slice(start, start + chunk_size)
        batch_rows = rows[batch]
        delta = _candidate_delta(batch_rows, cols[batch], values[batch], xr, q, pre, quantized_hidden)
        costs.append(
            2 * (delta * linear.T[batch_rows]).sum(dim=1)
            + delta.square().sum(dim=1) * curvature[batch_rows]
        )
    return torch.cat(costs)


def _best_move(rows, cost, shortlist, activation_changes, effective_w2):
    """Cross-row quadratic term for exact paired changes in block output."""
    best_cost, first = cost.min(dim=0)
    selected = first.reshape(1)
    rows = rows[shortlist]
    columns = effective_w2[:, rows]
    single_cost = cost[shortlist]
    pair_cost = (
        single_cost[:, None] + single_cost
        + 2 * (activation_changes @ activation_changes.T) * (columns.T @ columns)
    )
    valid = (rows[:, None] != rows).triu(diagonal=1)
    pair_cost.masked_fill_(~valid, torch.inf)
    paired_cost, pair = pair_cost.flatten().min(dim=0)
    if paired_cost < best_cost:
        width = len(shortlist)
        selected = shortlist[torch.stack((pair // width, pair % width))]
        best_cost = paired_cost
    return selected, best_cost, valid.sum().item()


@torch.inference_mode()
def refine(w1, w2, x, xr, q1, s1, effective_w2, *, budget=8, regularization=0.01,
           objective=None):
    """Apply at most one improving single or cross-row pair per search round.

    Preactivation gain only ranks candidate coordinates. In projected mode a
    local model ranks proposals and each move must reduce exact projected SSE.
    The fixed-scale input and output grids are in the rotated H64 basis.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not math.isfinite(regularization) or regularization < 0:
        raise ValueError("regularization must be finite and nonnegative")

    q = q1.clone()
    scales = s1.expand(-1, -1, 64).reshape_as(q)
    reference = x @ w1.T
    hidden = activation(reference)
    target = hidden @ w2.T
    pre = xr @ q.T
    quantized_hidden = activation(pre)
    residual = quantized_hidden @ effective_w2.T - target
    hidden_error = quantized_hidden - hidden
    stats = {
        "evaluations": 0,
        "single_evaluations": 0,
        "pair_evaluations": 0,
        "single_changes": 0,
        "pair_changes": 0,
        "regularization": regularization,
        "before": diagnostics(w2, effective_w2, hidden, quantized_hidden),
        "activation_before": _activation_stats(reference, pre),
    }
    column_norm = effective_w2.square().sum(dim=0)
    curvature = column_norm + regularization
    x_energy = xr.square().sum(0)
    for _ in range(budget if len(x) else 0):
        signal = residual if objective is None else objective.local_residual(target + residual)
        linear = signal @ effective_w2 + regularization * hidden_error
        # The conditional minimizer in activation space supplies a ranking target.
        desired_hidden = (quantized_hidden - linear / curvature.clamp_min(1e-30)).clamp_min(0)
        inverse = 16 * (desired_hidden.sqrt() / 16).clamp_max(1 - 1e-7).atanh()
        desired_pre = torch.where(desired_hidden > 0, inverse, pre.clamp_max(0))
        codes = ((q / scales + 3) / 2).round()
        proposals = []
        for direction in (-1, 1):
            rows, cols, values = _candidates(xr, x_energy, pre, desired_pre, codes, scales, direction)
            _, original_cols, original_values = _candidates(
                xr, x_energy, pre, reference, codes, scales, direction
            )
            distinct = original_cols != cols
            proposals.append((rows, cols, values))
            proposals.append((rows[distinct], original_cols[distinct], original_values[distinct]))
            _, leverage_cols, leverage_values = _candidates(
                xr, x_energy, pre, None, codes, scales, direction
            )
            distinct = (leverage_cols != cols) & (leverage_cols != original_cols)
            proposals.append((rows[distinct], leverage_cols[distinct], leverage_values[distinct]))
        rows, cols, values = (torch.cat(parts) for parts in zip(*proposals))
        if not len(rows):
            break
        cost = _score_candidates(
            rows, cols, values, xr, q, pre, quantized_hidden, linear, curvature
        )
        shortlist = cost.topk(min(32, len(cost)), largest=False).indices
        shortlist_delta = _candidate_delta(
            rows[shortlist], cols[shortlist], values[shortlist], xr, q, pre, quantized_hidden
        )
        selected, best_cost, pairs = _best_move(rows, cost, shortlist, shortlist_delta, effective_w2)
        stats["single_evaluations"] += len(rows)
        stats["pair_evaluations"] += pairs
        if best_cost >= 0:
            break

        changed_rows, changed_cols = rows[selected], cols[selected]
        changed_q = q[changed_rows]
        changed_q[torch.arange(len(selected), device=q.device), changed_cols] = values[selected]
        updated_pre = xr @ changed_q.T
        updated_hidden = activation(updated_pre)
        hidden_change = updated_hidden - quantized_hidden[:, changed_rows]
        output_change = hidden_change @ effective_w2[:, changed_rows].T
        verified_change = (
            (output_change * (2 * residual + output_change)).sum()
            + regularization * (
                hidden_change * (2 * hidden_error[:, changed_rows] + hidden_change)
            ).sum()
        )
        if objective is not None:
            current = target + residual
            verified_change = objective.score(current + output_change) - objective.score(current)
        if verified_change >= 0:
            break
        q[changed_rows] = changed_q
        pre[:, changed_rows] = updated_pre
        quantized_hidden[:, changed_rows] = updated_hidden
        hidden_error[:, changed_rows] = updated_hidden - hidden[:, changed_rows]
        residual += output_change
        counter = "single_changes" if len(selected) == 1 else "pair_changes"
        stats[counter] += 1

    final_pre = xr @ q.T
    stats["after"] = diagnostics(w2, effective_w2, hidden, activation(final_pre))
    stats["activation_after"] = _activation_stats(reference, final_pre)
    stats["evaluations"] = stats["single_evaluations"] + stats["pair_evaluations"]
    before, after = stats["before"], stats["after"]
    stats["objective_before"] = before["block_energy"] + regularization * before["hidden_energy"]
    stats["objective_after"] = after["block_energy"] + regularization * after["hidden_energy"]
    return q, stats
