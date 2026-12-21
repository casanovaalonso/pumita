"""Small independent NumPy FP64 oracle. Parameters are row-major gate, up, down."""

import numpy as np

WEIGHTS = np.array([
    1., 0., -.4, .9, .8, -.3,
    1., 0., .3, -.7, .9, .2,
    .7, -.5, .8, -.2, .4, .6,
])
HEAD = np.array([[.9, -.2], [-.3, .7], [.1, -.6], [.7, .8], [-.4, -.1]])


def tiny(x, weights):
    """Return logits and analytic derivatives through a 2→3→2 SwiGLU and fixed head."""
    x = np.asarray_chkfinite(x, dtype=np.float64)
    gate, up, down = np.split(np.asarray_chkfinite(weights, dtype=np.float64), 3)
    a = x @ gate.reshape(3, 2).T
    b = x @ up.reshape(3, 2).T
    sigmoid = 1 / (1 + np.exp(-a))
    silu = a * sigmoid
    hidden = silu * b
    readout = HEAD @ down.reshape(2, 3)
    logits = hidden @ readout.T

    def input_jacobian(slope):
        return np.einsum("vh,nh,ni->nvhi", readout, slope, x).reshape(*logits.shape, 6)

    dg = input_jacobian(b * sigmoid * (1 + a * (1 - sigmoid)))
    du = input_jacobian(silu)
    dd = np.einsum("vi,nh->nvih", HEAD, hidden).reshape(*logits.shape, 6)
    return logits, np.concatenate((dg, du, dd), axis=2)


def log_probs(logits):
    z = np.asarray_chkfinite(logits, dtype=np.float64)
    centered = z - z.max(axis=1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))


def predictive_fisher(logits, jacobians):
    """Mean Jᵀ(diag(p)−ppᵀ)J over prefixes, using the full vocabulary."""
    z = np.asarray_chkfinite(logits, dtype=np.float64)
    j = np.asarray_chkfinite(jacobians, dtype=np.float64)
    if z.ndim != 2 or not z.size or j.ndim != 3 or j.shape[:2] != z.shape:
        raise ValueError("expected logits [N,V] and jacobians [N,V,P]")
    p = np.exp(log_probs(z))
    # Softmax ignores common shifts. Remove them before the dense product.
    j = j - j[:, :1, :]
    return np.mean([a.T @ (np.diag(q) - np.outer(q, q)) @ a
                    for a, q in zip(j, p)], axis=0)
