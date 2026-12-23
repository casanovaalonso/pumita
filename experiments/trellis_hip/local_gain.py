"""Calibration-only gain steps for isolated MoE projections and routed outputs."""
import numpy as np


def jacobian_terms(gate, up, d, p, target):
    """J'W residual and diag(J'WJ) for row gains at one. W=diag(p**2)."""
    sig = 1 / (1 + np.exp(-np.clip(gate, -80, 80)))
    h = gate * sig * up
    y = h @ d.T
    weights = p[:, None]**2
    residual = weights * (target - y)
    back = residual @ d
    norm = np.sum(d*d, axis=0, dtype="d")
    # Scaling the gate row acts before SiLU. Scaling up acts linearly.
    dg = h * (1 + gate * (1-sig))
    num = [np.sum(v*back, axis=0, dtype="d") for v in (dg, h)]
    den = [norm * np.sum(weights*v*v, axis=0, dtype="d") for v in (dg, h)]
    return (np.concatenate([*num, np.sum(y*residual, axis=0, dtype="d")]),
            np.concatenate([*den, np.sum(weights*y*y, axis=0, dtype="d")]))


def proposal(num, den):
    # A damped diagonal Gauss-Newton step for a single projection.
    reg = den + .05*den.mean()
    step = np.divide(num, reg, out=np.zeros_like(num), where=reg > 0)
    return (1 + np.clip(.25*step, -.2, .2)).astype("f")


def mixture_step(weighted, residual, k):
    """Parallel down-row updates. A 1/k step limits the sum over active routes."""
    num = np.sum(weighted*residual, axis=0, dtype="d")
    den = np.sum(weighted*weighted, axis=0, dtype="d")
    reg = k*(den + .05*den.mean())
    step = np.divide(num, reg, out=np.zeros_like(num), where=reg > 0)
    return np.clip(step, -.2, .2)


def apply_gain(blocks, gains):
    from evaluation.ember_joint import fold_rows
    for matrix, gain in zip(blocks, gains, strict=True):
        fold_rows(matrix.reshape(len(gain), -1), gain.astype("f"), high=False)


def fit_expert(blocks, x, p, target, decode):
    """Accept only a decrease in actual routed calibration loss after packing."""
    if not len(x):
        return blocks, False
    width = x.shape[1]
    gu = decode(blocks[:2], width)
    mid = gu.shape[0]//2
    d = decode(blocks[2], mid)
    g = x @ gu[:mid].T
    u = x @ gu[mid:].T
    num, den = jacobian_terms(g, u, d, p, target)
    gains = [proposal(a, b) for a,b in zip(np.split(num, [mid, 2*mid]), np.split(den, [mid, 2*mid]))]
    changed = blocks.copy()
    apply_gain(changed, gains)

    def loss(g, u, down):
        y = (g / (1 + np.exp(-np.clip(g, -80, 80))) * u) @ down.T
        return np.sum(((y-target)*p[:,None])**2, dtype="d")
    old = loss(g, u, d)
    gu = decode(changed[:2], width)
    new = loss(x @ gu[:mid].T, x @ gu[mid:].T, decode(changed[2], mid))
    return (changed, True) if new < old else (blocks, False)


def fit_mixture(blocks, train, banks, decode):
    from qwen_layer import weights, hidden, check_repeat
    x, ids, prob = train
    width = x.shape[1]
    residual = np.zeros_like(x, dtype="d")
    cached = []
    for e, payload in enumerate(blocks):
        i, s = np.nonzero(ids == e)
        if not len(i):
            continue
        a, p = x[i], prob[i,s,None]
        g, u, d = weights(banks, e)
        target = hidden(a, g, u) @ d.T
        gu = decode(payload[:2], width)
        mid = gu.shape[0]//2
        h = hidden(a, gu[:mid], gu[mid:])
        q = h @ decode(payload[2], mid).T
        residual[i] += (target*p).astype("d") - (q*p)
        cached.append((e, i, p, h, q*p))
    before = np.sum(residual**2)
    changed = blocks.copy()
    updated = residual.copy()
    for e, i, p, h, y in cached:
        gain = 1 + mixture_step(y, residual[i], ids.shape[1])
        apply_gain(changed[e, 2:], [gain])
        updated[i] += y.astype("d") - (h @ decode(changed[e,2], h.shape[1]).T)*p
    after = np.sum(updated**2)
    check_repeat(changed.reshape(-1,18)[:,2:], blocks.reshape(-1,18)[:,2:])
    if not np.isfinite(before) or not np.isfinite(after):
        raise ValueError("Invalid routed calibration loss")
    if after < before:
        return changed, float(after / before)
    return blocks, 1.0
