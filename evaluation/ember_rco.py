"""Binary equal-cost specialization of RCO (IST-DASLab, arXiv:2605.00649)."""
import torch
import numpy as np


def check_payload(base, trial, before, after):
    """Only exchanged experts may differ. Q4_0 costs twice as much as Trellis."""
    changed = {
        f"blocks.{e // 32 + 1}.ffn.w_{proj}.{e % 32}": e in after
        for e in before ^ after for proj in ("gate", "up", "down")
    }
    if (len(before) != len(after) or set(base.keys()) != set(trial.keys())
            or not set(changed).issubset(base.keys())):
        raise ValueError("Mismatched expert or tensor inventory")
    delta = 0
    for key in base.keys():
        a, b = base.get_tensor(key), trial.get_tensor(key)
        delta += b.nbytes - a.nbytes
        if key in changed:
            low, high = (a, b) if changed[key] else (b, a)
            if low.dtype != np.uint8 or high.dtype != np.uint8 or high.nbytes != 2 * low.nbytes:
                raise ValueError(f"Unexpected expert precision for {key}")
        elif (a.dtype != b.dtype or a.shape != b.shape
              or not np.array_equal(a.reshape(-1).view('u1'), b.reshape(-1).view('u1'))):
            raise ValueError(f"Unmatched tensor {key}")
    if delta:
        raise ValueError("Payload byte totals differ")


def tangent(z, g):
    # Rescale the normal without losing it at saturated logits.
    n = (-torch.nn.functional.softplus(z) - torch.nn.functional.softplus(-z)).softmax(0)
    return g - n * (n @ g) / (n @ n)


def retract(z, budget):
    """Shift all log-odds until expected promotions match the exact target."""
    if not 0 < budget < len(z) or not torch.isfinite(z).all():
        raise ValueError("Invalid budget or logits")
    lo, hi = -z.max() - 40, -z.min() + 40
    for _ in range(55):
        mid = (lo + hi) / 2
        if (z + mid).sigmoid().sum() < budget:
            lo = mid
        else:
            hi = mid
    return z + (lo + hi) / 2


def advance(z, grad, m, v, step, budget, lr):
    """Riemannian Adam on CPU in FP64 with transported first moment."""
    g = tangent(z, grad)
    m = .9*m + .1*g
    v = .999*v + .001*g.square()
    direction = (m / (1-.9**step)) / ((v / (1-.999**step)).sqrt() + 1e-8)
    z = retract(z - lr*direction, budget)
    return z, tangent(z, m), v


def draw(z, noise, budget, temperature):
    """Exact binary knapsack forward, logistic straight-through backward."""
    if temperature <= 0 or not 0 < budget < len(z):
        raise ValueError("Invalid temperature or budget")
    score = (z + noise) / temperature
    soft = score.sigmoid()
    hard = torch.zeros_like(z)
    hard[score.topk(budget).indices] = 1
    return hard + (soft - soft.detach())


def parallel_kda(q, k, v, log_decay, beta):
    """Zero-state KDA for short search windows, with normalized keys and queries.

    Each write adds k_j outer u_j to the decayed state. The earlier writes
    contribute a strictly lower triangular term to the prediction of v_i.
    Solve for all innovations u_i in parallel by nilpotent doubling.
    """
    q, k, v, log_decay = (x.transpose(1, 2) for x in (q, k, v, log_decay))
    beta = beta.transpose(1, 2).unsqueeze(-1)
    prefix = log_decay.cumsum(-2)
    diff = prefix.unsqueeze(-2) - prefix.unsqueeze(-3)
    # Positive entries are future positions, which are masked out below.
    past = diff.clamp_max(0).exp() * k.unsqueeze(-3)
    lower = (k.unsqueeze(-2) * past).sum(-1).tril(-1)
    read = (q.unsqueeze(-2) * past).sum(-1).tril() * (q.shape[-1] ** -.5)
    power = -beta * lower
    u = beta * v
    span = 1
    while span < q.shape[-2]:
        u = u + power @ u
        span *= 2
        if span < q.shape[-2]:
            power = power @ power
    return (read @ u).transpose(1, 2).contiguous()


class _ScaledBMM(torch.autograd.Function):
    """Expand frozen Q4 codes only for the current matmul, including backward."""

    @staticmethod
    def forward(ctx, x, codes, scale):
        ctx.save_for_backward(codes, scale)
        weights = (codes * scale).flatten(2)
        return torch.bmm(x, weights.transpose(1, 2))

    @staticmethod
    def backward(ctx, grad):
        codes, scale = ctx.saved_tensors
        return torch.bmm(grad, (codes * scale).flatten(2)), None, None


scaled_bmm = _ScaledBMM.apply


def check_teacher(meta, pool, source, weights, ids):
    expected = dict(seed=20261223, tokens=276480, pool=pool, source=source,
                    weights=weights, ids=ids)
    if any(meta.get(k) != value for k, value in expected.items()):
        raise ValueError("Wrong Ember calibration sample or checkpoint")


def final_mask(result):
    """Only export the preselected final iteration under the Ember budget."""
    z = torch.tensor(result["logits"], dtype=torch.float64)
    trace = torch.tensor(result["trace"], dtype=torch.float64)
    if (result["step"] != 960 or z.shape != (736,) or trace.shape != (960,3)
            or not torch.isfinite(z).all() or not torch.isfinite(trace).all()
            or trace[:, 2].abs().max() >= 1e-9 or (trace[:, 1] <= 0).any()
            or abs(z.sigmoid().sum().item()-248) >= 1e-9):
        raise ValueError("Invalid Ember RCO history")
    chosen = sorted(z.topk(248).indices.tolist())
    if chosen != result["promoted"]:
        raise ValueError("Stale allocation")
    return set(chosen)
