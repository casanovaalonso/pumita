"""Source-centered least squares for a down projection after gate/up compression."""
import numpy as np


def compensate(w, z, q, ridge=.05):
    """Return a corrected FP32 weight target and unnormalized student moments.

    Minimize ||q T' - z W'||_F^2 + lambda ||T - W||_F^2 before coding T.
    The second term anchors directions weakly observed during calibration.
    """
    if (w.ndim != 2 or q.ndim != 2 or q.shape != z.shape or w.shape[1] != q.shape[1]
            or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Invalid down projection, activations or ridge")
    gram = q.T @ q
    a = gram.astype("d")
    damping = ridge * np.trace(a) / len(a)
    if not np.isfinite(damping) or damping <= 0:
        raise ValueError("Invalid calibration energy")
    a.flat[::len(a)+1] += damping
    # Form the small hidden-width cross moment before multiplying by W.
    delta = np.linalg.solve(a, q.astype("d").T @ (z.astype("d") - q))
    target = (w + w @ delta.T).astype("f")
    if not np.isfinite(target).all():
        raise ValueError("Nonfinite compensated target")
    return target, gram
