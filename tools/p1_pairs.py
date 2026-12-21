"""One calibration-loss refinement step for fixed-scale Q2 weights."""

import torch


_PAIR_BLOCK = 16


def _best_moves(x, columns, widths, gains):
    """Return the best gain and one or two directional shortlist indices."""
    best_gain, first = gains.flatten(1).max(dim=1)
    second = torch.full_like(first, -1)
    k = columns.size(1)
    if k == 1:
        return best_gain, first, second

    activations = x.T[columns]
    deltas = torch.stack((-widths, widths), dim=-1)
    ranks = torch.arange(k, device=x.device)
    for start in range(0, k - 1, _PAIR_BLOCK):
        stop = min(start + _PAIR_BLOCK, k - 1)
        cross = torch.bmm(activations[:, start:stop], activations.transpose(1, 2))
        left_delta = deltas[:, start:stop, :, None, None]
        right_delta = deltas[:, None, None, :, :]
        # Distinct coordinates have H_ij = X_i.T @ X_j. The ridge only
        # contributes to the diagonal already counted by the single gains.
        pair_gains = (
            gains[:, start:stop, :, None, None]
            + gains[:, None, None, :, :]
            - 2 * cross[:, :, None, :, None] * left_delta * right_delta
        )
        repeated_or_reversed = ranks[start:stop, None] >= ranks
        pair_gains.masked_fill_(repeated_or_reversed[:, None, :, None], -torch.inf)
        pair_gain, pair = pair_gains.flatten(1).max(dim=1)
        improved = pair_gain > best_gain
        first = torch.where(improved, pair // (2 * k) + 2 * start, first)
        second = torch.where(improved, pair % (2 * k), second)
        best_gain = torch.where(improved, pair_gain, best_gain)
    return best_gain, first, second


def _refine_rows(w, x, q, s, ridge, diagonal, topk):
    e = w - q
    residual = e @ x.T
    gradient = residual @ x + ridge * e
    width = (2 * s).expand(-1, -1, 64).reshape_as(q)
    penalty = width * diagonal
    down = width * (-2 * gradient - penalty)
    up = width * (2 * gradient - penalty)
    down.masked_fill_(q <= -1.5 * width, -torch.inf)
    up.masked_fill_(q >= 1.5 * width, -torch.inf)

    columns = torch.maximum(down, up).topk(topk, dim=1).indices
    gains = torch.stack((down.gather(1, columns), up.gather(1, columns)), dim=-1)
    widths = width.gather(1, columns)
    gain, first, second = _best_moves(x, columns, widths, gains)

    # Index 2 * rank is the downward move and 2 * rank + 1 is upward.
    directions = torch.stack((first, second.clamp_min(0)), dim=1)
    moved_columns = columns.gather(1, directions // 2)
    moves = widths.gather(1, directions // 2) * (2 * (directions % 2) - 1)
    moves[:, 1].masked_fill_(second < 0, 0)
    candidate = q.clone().scatter_add_(1, moved_columns, moves)

    # Recompute the actual row costs to guard against cancellation in near ties.
    new_e = w - candidate
    old_cost = residual.square().sum(dim=1) + ridge * e.square().sum(dim=1)
    new_cost = (new_e @ x.T).square().sum(dim=1) + ridge * new_e.square().sum(dim=1)
    accept = (gain > 0) & (new_cost < old_cost)
    return torch.where(accept[:, None], candidate, q)


@torch.no_grad()
def refine_pairs(w, x, q, s, topk=8):
    """Take at most one improving adjacent move or pair of moves per row.

    ``w``, ``x`` and ``q`` are float32 matrices on the same device, and ``s``
    contains the fixed Q2 scales from ``amd_q2.quantize``. The rows of ``x``
    may already be weighted. ``topk`` limits the pair search by coordinate,
    ranking each coordinate by its best legal single move, including losses.
    Values of zero or one restrict the search to single moves.
    """
    if topk < 0:
        raise ValueError("topk must be non-negative")
    if not x.numel() or not q.numel():
        return q.clone()

    k = min(max(topk, 1), w.size(1))
    squared_x = x.square()
    ridge = 0.1 * squared_x.sum() / w.size(1)
    diagonal = squared_x.sum(dim=0) + ridge
    del squared_x

    # Bound the largest temporary per row in the activation gather and pair search.
    elements_per_row = max(w.size(1), k * x.size(0), 4 * k * min(k, _PAIR_BLOCK))
    rows_per_batch = max(1, min(256, (1 << 21) // elements_per_row))
    result = torch.empty_like(q)
    for start in range(0, len(w), rows_per_batch):
        rows = slice(start, start + rows_per_batch)
        result[rows] = _refine_rows(w[rows], x, q[rows], s[rows], ridge, diagonal, k)
    return result
