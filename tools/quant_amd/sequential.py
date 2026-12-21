"""Asymmetric reconstruction: the student uses its own quantized prefix."""

import torch
import torch.nn.functional as F

from amd_q2 import rotate
from qwen3_ldlq import factor, encode_rows
from qwen3_trellis import init_device
from .model import ffn_key, TYPE
from .artifact import export


def corrected_weight(w, x, target, damping=0.05):
    """Minimize ||X V' - target||² + lambda ||V - W||² using the smaller system."""
    if damping <= 0 or x.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("Invalid asymmetric regression")
    residual = target - x @ w.T
    ridge = damping * x.square().sum() / x.shape[1]
    if not torch.isfinite(ridge) or ridge <= 0:
        raise ValueError("Invalid activation energy")
    dual = len(x) < x.shape[1]
    a = x @ x.T if dual else x.T @ x
    a.diagonal().add_(ridge)
    # FP64 solve on the host as in the LDLQ factorization.
    rhs = x if dual else x.T @ residual
    sol = torch.linalg.solve(a.cpu().double(), rhs.cpu().double()).to(x)
    return w + (residual.T @ sol if dual else sol.T)


@torch.no_grad()
def encode_projection(student, dev, key, w, x, target, exact, rows):
    tensor = student.tensors[key]
    if tensor.tensor_type != TYPE.TRELLIS2:
        raise ValueError(f"Sequential LDLQ requires Trellis2: {key}")
    old = student.weight(key)
    rotated = rotate(x)
    baseline = rotated @ old.T
    before = (baseline - target).square().sum(0)
    count = min(rows or len(w), len(w))
    # A row cap allows targeted exact searches on the highest-error outputs.
    idx = before.topk(count).indices.sort().values
    adjusted = corrected_weight(w[idx], x, target[:, idx])
    gram = (rotated.T @ rotated) / len(x)
    lower, diag = factor(gram.cpu().numpy())
    encoded = encode_rows(dev, adjusted, student.table, lower, diag, exact=exact)
    candidate = student.decode(encoded, TYPE.TRELLIS2)
    after = (rotated @ candidate.T - target[:, idx]).square().sum(0)
    accept = after < before[idx]
    chosen = idx[accept]
    raw = tensor.data.copy()
    raw[chosen.cpu().numpy()] = encoded[accept.cpu().numpy()]
    old[chosen] = candidate[accept]
    out = rotated @ old.T
    stats = dict(
        tried=count,
        accepted=len(chosen),
        sse_before=before.sum().item(),
        sse_after=(out - target).square().sum().item(),
    )
    print(key, stats, flush=True)
    return raw, out, stats


@torch.no_grad()
def sequential(teacher, student, ids, output, layers, exact=False, rows=None, carry=0.0):
    if not layers or not 0 <= carry <= 1 or (rows is not None and rows < 1):
        raise ValueError("Invalid layer, row or residual settings")
    xt, xq = teacher.embedding(ids), student.embedding(ids)
    changes, report = {}, {}
    dev = init_device()
    try:
        for i in range(max(layers) + 1):
            if i not in layers:
                xt, xq = teacher.layer(xt, i), student.layer(xq, i)
                continue
            rt, zt = teacher.attention(xt, i)
            rq, zq = student.attention(xq, i)
            zt, zq = zt.flatten(0, 1), zq.flatten(0, 1)

            def fit(p, x, w, target):
                key = ffn_key(i, p)
                raw, y, stats = encode_projection(student, dev, key, w, x, target, exact, rows)
                changes[key] = (TYPE.TRELLIS2, raw)
                report[key] = stats
                return y

            def incoming(p):
                w = teacher.weight(ffn_key(i, p))
                target = F.linear(zt, w)
                return target, fit(p, zq, w, target)

            gt, gq = incoming("gate")
            ut, uq = incoming("up")
            down = teacher.weight(ffn_key(i, "down"))
            yt = F.linear(F.silu(gt) * ut, down)
            target = yt + carry * (rt - rq).flatten(0, 1)
            yq = fit("down", F.silu(gq) * uq, down, target)
            xt = rt + yt.view_as(rt)
            xq = rq + yq.view_as(rq)
            report[str(i)] = dict(relative_prefix_error=((xt - xq).norm() / xt.norm()).item())
            del down, gt, gq, ut, uq, yt, yq
    finally:
        dev.close()
    export(student, output, "seq-viterbi" if exact else "seq-ldlq", changes)
    return report
