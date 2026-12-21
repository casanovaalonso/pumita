"""Fit all three SwiGLU projections against a single FFN output, in packed form."""

import numpy as np
import torch

from qwen3_ldlq import viterbi
from qwen3_trellis import init_device
from .artifact import export
from .model import PROJS, TYPE, ffn_key, mlp
from .fisher import q4_blocks


def block_size(kind):
    if kind == TYPE.TRELLIS2:
        return 64
    if kind == TYPE.Q4_0:
        return 32
    raise ValueError(f"Unknown joint projection type {kind}")


def fit_scales(x, target, weights, kinds, steps, lr):
    """Simultaneous differentiable gain update per packed block."""
    if steps < 1 or lr <= 0:
        raise ValueError("Invalid scale optimizer settings")
    blocks = {p: w.view(len(w), -1, block_size(kinds[p])) for p, w in weights.items()}
    gains = {
        p: torch.ones(b.shape[:2], device=b.device, requires_grad=True) for p, b in blocks.items()
    }
    optimizer = torch.optim.Adam(gains.values(), lr=lr, eps=1e-12)
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            matrices = {
                p: (b * gains[p][..., None]).reshape_as(weights[p]) for p, b in blocks.items()
            }
            loss = (
                mlp(x, matrices, kinds) - target
            ).square().sum() / target.square().sum().clamp_min(1e-20)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(gains.values()), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for g in gains.values():
                    g.clamp_(0.8, 1.2)
            del matrices
    return {p: g.detach().cpu().numpy() for p, g in gains.items()}


def scaled(raw, gain):
    b = raw.copy().reshape(*gain.shape, 18)
    scale = b[:, :, :2].copy().view("<f2")
    new = (scale * gain[..., None]).astype("<f2")
    if not np.isfinite(new).all():
        raise FloatingPointError("Invalid rounded projection scale")
    b[:, :, :2] = new.view("u1")
    return b.reshape(raw.shape)


def recode(dev, proposed, previous, kind):
    if kind == TYPE.Q4_0:
        return q4_blocks(proposed).cpu().numpy()
    scales = previous.reshape(-1, 18)[:, :2].copy().view("<f2")
    raw = viterbi(dev, proposed.reshape(-1, 64).cpu().numpy(), np.ones(64, "f4"), scales)
    return raw.reshape(previous.shape)


@torch.no_grad()
def optimize_layer(student, i, x, target, dev, rows, steps, lr):
    weights, kinds = student.ffn(i)
    raw = {p: student.tensors[ffn_key(i, p)].data.copy() for p in PROJS}

    def error():
        return (mlp(x, weights, kinds) - target).square().sum().item()

    best = error()
    stats = {"before": best}
    for p in PROJS:
        # Gradients through both the nonlinear gate and the current down matrix.
        with torch.enable_grad():
            w = weights[p].requires_grad_()
            loss = (mlp(x, weights, kinds) - target).square().sum()
            (grad,) = torch.autograd.grad(loss, w)
            w.requires_grad_(False)
        count = min(rows, len(w))
        idx = (grad.norm(dim=1) * w.norm(dim=1)).topk(count).indices
        host_idx = idx.cpu().numpy()
        base = w[idx]
        direction = torch.nn.functional.normalize(grad[idx], dim=1) * base.norm(dim=1, keepdim=True)
        old = raw[p][host_idx].copy()
        accepted = old
        # Each candidate is decoded and judged by the actual whole-FFN objective.
        for radius in (0.12, 0.32):
            packed = recode(dev, base - radius * direction, old, kinds[p])
            w[idx] = student.decode(packed, kinds[p])
            value = error()
            if value < best:
                best, accepted = value, packed
        w[idx] = student.decode(accepted, kinds[p])
        raw[p][host_idx] = accepted
        stats[p] = dict(sse=best, changed_rows=int((accepted != old).any(1).sum()))
        del grad, loss
    gains = fit_scales(x, target, weights, kinds, steps, lr)
    candidate = {p: scaled(raw[p], gains[p]) for p in PROJS}
    for p in PROJS:
        weights[p] = student.decode(candidate[p], kinds[p])
    rounded = error()
    stats["scales_accepted"] = rounded < best
    if rounded < best:
        best, raw = rounded, candidate
    else:
        for p in PROJS:
            weights[p] = student.decode(raw[p], kinds[p])
    stats["after"] = best
    return raw, weights, kinds, stats


@torch.no_grad()
def joint(teacher, student, train, valid, output, layers, rows, steps, lr):
    if not layers or rows < 1:
        raise ValueError("Select layers and a positive number of rows")
    ids = np.concatenate((train, valid))
    xt, xq = teacher.embedding(ids), student.embedding(ids)
    changes, report = {}, {}
    n = len(train)
    dev = init_device()
    try:
        for i in range(max(layers) + 1):
            if i not in layers:
                xt, xq = teacher.layer(xt, i), student.layer(xq, i)
                continue
            rt, zt = teacher.attention(xt, i)
            rq, zq = student.attention(xq, i)
            target = mlp(zt, *teacher.ffn(i))
            before = mlp(zq[n:], *student.ffn(i))
            raw, w, kinds, stats = optimize_layer(
                student, i, zq[:n], target[:n], dev, rows, steps, lr
            )
            y = mlp(zq, w, kinds)
            stats.update(
                dev_before=(before - target[n:]).square().sum().item(),
                dev_after=(y[n:] - target[n:]).square().sum().item(),
            )
            report[str(i)] = stats
            print("joint", i, stats, flush=True)
            for p in PROJS:
                changes[ffn_key(i, p)] = (kinds[p], raw[p])
            xt, xq = rt + target, rq + y
            del w
    finally:
        dev.close()
    export(student, output, "joint-gud", changes)
    return report
