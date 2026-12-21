"""Paired document bootstrap for the frozen Granite development comparison."""
import numpy as np


def summarize(kl):
    """Summarize 64 aligned document KL means per arm."""
    arms = ("base", "independent", "joint", "random", "shuffled")
    if not isinstance(kl, dict) or set(kl) != set(arms):
        raise ValueError("expected exactly the five Granite arms")
    values = {}
    for arm in arms:
        try:
            a = np.asarray(kl[arm], dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid KL for {arm}") from exc
        if a.shape != (64,) or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError(f"expected 64 finite nonnegative KL means for {arm}")
        values[arm] = a

    means = {arm: float(values[arm].mean()) for arm in arms}
    comparators = ("independent", "base", "random", "shuffled")
    delta = np.stack([values["joint"] - values[arm] for arm in comparators])
    rng = np.random.default_rng(731)
    draws = np.empty((len(comparators), 20000), dtype=np.float64)
    for start in range(0, 20000, 500):
        indices = rng.integers(0, 64, size=(500, 64))
        draws[:, start:start + 500] = delta[:, indices].mean(axis=2)
    differences = {}
    for i, arm in enumerate(comparators):
        ci = np.percentile(draws[i], [2.5, 97.5])
        differences[f"joint-{arm}"] = {
            "mean": float(delta[i].mean()), "ci95": ci.tolist()
        }
    expand = (differences["joint-independent"]["ci95"][1] < 0
              and means["joint"] <= means["base"])
    return {"means": means, "differences": differences, "expand": bool(expand),
            "bootstrap": {"unit": "document", "paired": True, "stratified": False,
                          "samples": 20000, "seed": 731, "confidence": 0.95}}
