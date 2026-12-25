"""Collect verified routing frequencies, compute activation moments on demand."""

from dataclasses import asdict

import numpy as np

from ..core import Adapter, CalibrationStats, ModelSpec
from ..storage import atomic, canonical, read


def validate(stats):
    spec = stats.spec
    if not isinstance(stats.identity, str) or not stats.identity or len(stats.counts) != spec.layers:
        raise ValueError("Invalid calibration source or layer count")
    for counts in stats.counts:
        if len(counts) != spec.experts or any(type(n) is not int or not 0 <= n <= 0xFFFFFFFF for n in counts):
            raise ValueError("Invalid calibration counts")
        tokens, remainder = divmod(sum(counts), spec.top_k)
        if remainder or not tokens or max(counts) > tokens:
            raise ValueError("Counts inconsistent with distinct top-k routes")
    return stats


def calibrate(adapter: Adapter, output):
    counts = [list(adapter.counts(layer)) for layer in range(adapter.spec.layers)]
    stats = validate(CalibrationStats(adapter.spec, adapter.identity, counts))
    data = canonical(dict(format="pumita-calibration-v1", **asdict(stats)))
    if output.exists() and output.read_bytes() != data:
        raise FileExistsError(f"Different calibration exists at {output}")
    atomic(output, data)
    return stats


def load_stats(path):
    data = read(path)
    if data.pop("format") != "pumita-calibration-v1":
        raise ValueError("Unsupported calibration version")
    data["spec"] = ModelSpec(**data["spec"])
    return validate(CalibrationStats(**data))


def moments(x, gate, up):
    """SwiGLU teacher. Use the same FP32 order as the published BF16 pipeline."""
    if not len(x):
        return np.eye(gate.shape[1], dtype="f"), np.eye(gate.shape[0], dtype="f")
    with np.errstate(over="raise", invalid="raise"):
        v = x @ gate.T
        hidden = (v / (1 + np.exp(-np.clip(v, -80, 80)))) * (x @ up.T)
        return x.T @ x, hidden.T @ hidden
