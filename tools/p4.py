"""Search expert hidden-unit orders in the physical H64 layout."""

import math

import torch

if __package__:
    from .amd_q2 import activation
else:
    from amd_q2 import activation


def physical_groups(width, device=None):
    """Return original column positions grouped exactly as amd_q2.rotate."""
    if width <= 0 or width % 64:
        raise ValueError("the hidden width must be a positive multiple of 64")
    return torch.arange(width, device=device).reshape(64, -1).T.contiguous()


def inverse(order):
    """Validate a hidden-unit order and return its inverse."""
    if order.ndim != 1 or order.dtype != torch.long:
        raise ValueError("expected a one-dimensional long permutation")
    indices = torch.arange(order.numel(), device=order.device)
    sorted_order, inverse_order = order.sort()
    if not torch.equal(sorted_order, indices):
        raise ValueError("each hidden index must occur exactly once")
    return inverse_order


def apply(w1, w2, order):
    """Move hidden units together in both original-basis expert matrices."""
    return w1.index_select(0, order), w2.index_select(1, order)


def random_orders(width, count, seed, device):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(count):
        yield torch.randperm(width, generator=rng).to(device)


def heuristic_orders(w1, w2, x):
    groups = physical_groups(w1.size(0), w1.device)
    activations = activation(x.float() @ w1.float().T)
    energy_order = activations.square().sum(0).argsort(descending=True, stable=True)
    norm_order = w2.float().square().sum(0).argsort(descending=True, stable=True)
    placements = (
        energy_order.reshape_as(groups),
        norm_order.reshape_as(groups),
        norm_order.reshape(64, -1).T,
    )
    for placement in placements:
        order = torch.empty_like(energy_order)
        order[groups] = placement
        yield order


@torch.no_grad()
def choose(w1, w2, x, score, random_count=0, swaps=0, seed=0):
    """Minimize a caller-supplied calibration loss over hidden-unit orders.

    x contains original inputs to W1. score(order) receives the proposed
    new-to-old index order for full-output evaluation after requantization.
    """
    if random_count < 0 or swaps < 0:
        raise ValueError("search budgets must be nonnegative")
    width = w1.size(0)
    group_count = physical_groups(width).size(0)
    identity = torch.arange(width, device=w1.device)
    best = None
    best_loss = math.inf

    def consider(order):
        nonlocal best, best_loss
        loss = float(score(order))
        if not math.isfinite(loss):
            return
        if loss < best_loss or (loss == best_loss and order.tolist() < best.tolist()):
            best, best_loss = order, loss

    consider(identity)
    for order in random_orders(width, random_count, seed, w1.device):
        consider(order)
    for order in heuristic_orders(w1, w2, x):
        consider(order)
    if best is None:
        raise ValueError("score returned no finite calibration losses")

    if group_count > 1:
        rng = torch.Generator(device="cpu").manual_seed(seed)
        positions = torch.randint(64, (swaps, 2), generator=rng).tolist()
        pairs = torch.randint(group_count, (swaps,), generator=rng).tolist()
        shifts = torch.randint(1, group_count, (swaps,), generator=rng).tolist()
        for (first_slot, second_slot), first_group, shift in zip(positions, pairs, shifts):
            second_group = (first_group + shift) % group_count
            first = first_slot * group_count + first_group
            second = second_slot * group_count + second_group
            order = best.clone()
            order[[first, second]] = best[[second, first]]
            consider(order)
    return best
