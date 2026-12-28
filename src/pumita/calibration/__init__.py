"""Collect verified routing frequencies, compute activation moments on demand."""

from dataclasses import asdict

import numpy as np

from ..core import CalibrationStats, ModelSpec, RoutingSource
from ..provenance import source_receipt
from ..storage import atomic, canonical, read


def validate(stats):
    spec = stats.spec
    if stats.usage not in ("experimental", "publishable"):
        raise ValueError("Unknown calibration usage")
    if stats.usage == "publishable":
        source_receipt(stats.provenance, stats.identity)
    if not isinstance(stats.identity, str) or not stats.identity or len(stats.counts) != spec.layers:
        raise ValueError("Invalid calibration source or layer count")
    for counts in stats.counts:
        if len(counts) != spec.experts or any(type(n) is not int or not 0 <= n <= 0xFFFFFFFF for n in counts):
            raise ValueError("Invalid calibration counts")
        tokens, remainder = divmod(sum(counts), spec.top_k)
        if remainder or not tokens or max(counts) > tokens:
            raise ValueError("Counts inconsistent with distinct top-k routes")
    return stats


def calibrate(adapter: RoutingSource, output, *, publishable=False):
    counts = [list(adapter.counts(layer)) for layer in range(adapter.spec.layers)]
    identity = adapter.identity
    provenance = getattr(adapter, "provenance", None) if publishable else None
    stats = validate(CalibrationStats(adapter.spec, identity, counts,
                                    "publishable" if publishable else "experimental", provenance))
    data = canonical(dict(format="pumita-calibration-v1", **asdict(stats)))
    if output.exists() and output.read_bytes() != data:
        raise FileExistsError(f"Different calibration exists at {output}")
    atomic(output, data)
    return stats


def load_stats(path):
    data = read(path)
    if not isinstance(data, dict) or data.pop("format", None) != "pumita-calibration-v1":
        raise ValueError("Unsupported calibration version")
    data["spec"] = ModelSpec(**data["spec"])
    return validate(CalibrationStats(**data))


def hidden(x, gate, up):
    v = x @ gate.T
    return (v / (1 + np.exp(-np.clip(v, -80, 80)))) * (x @ up.T)


def moment(x):
    return x.T @ x if len(x) else np.eye(x.shape[1], dtype="f")


def swiglu_moments(x, weights):
    """Unnormalized input second moment for each projection in gate/up/down order."""
    gate, up, _ = weights
    g, h = moments(x, gate, up)
    return g, g, h


def moments(x, gate, up):
    """SwiGLU teacher. Use the same FP32 order as the published BF16 pipeline."""
    if not len(x):
        return np.eye(gate.shape[1], dtype="f"), np.eye(gate.shape[0], dtype="f")
    with np.errstate(over="raise", invalid="raise"):
        return moment(x), moment(hidden(x, gate, up))
