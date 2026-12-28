"""Deterministic, model-independent H64/Q4 allocation for routed experts.

Targets describe matrix payloads: H64 is 18 bytes per 64 weights (2.25
bpw), Q4 is 34 (4.25 bpw). Q4 additionally stores a 16-byte matrix
header. Selection deliberately rounds the payload target before adding
headers, so nominal published recipes remain reproducible.

Mixed policies share quotas between layers and rank experts *within*
each layer by descending calibration count, then ascending expert ID.
``mixed-down`` changes only down projections. ``mixed-expert`` balances
down-only and full upgrades: among equally close payloads it chooses the
full quota nearest one sixth of the upgraded matrix count, subject to
capacity. This gives four down upgrades for every full upgrade until
the down quota fills. A full upgrade includes its down projection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real
from typing import TYPE_CHECKING

from ..quantizers import matrix_bytes

if TYPE_CHECKING:
    from pumita.core import ExpertSpec, ModelSpec, QuantizationConfig

__all__ = ["PrecisionPlan", "plan_precision"]

_Q4_HEADER_BYTES = 16
_POLICIES = ("uniform", "mixed-down", "mixed-expert", "explicit")


@dataclass(frozen=True)
class PrecisionPlan:
    """Immutable per-expert codec decisions and exact routed-weight costs.

    Costs exclude shared codec tables, container metadata, non-expert
    tensors and alignment. ``expert_bytes`` includes all Q4 role headers.
    ``bpw`` therefore describes storage, while ``payload_bpw`` describes
    the nominal precision selected by the policy.
    """

    spec: ModelSpec
    policy: str
    requested_bpw: float
    decisions: tuple[tuple[tuple[str, ...], ...], ...]
    down_quota: int | None = None
    full_quota: int | None = None

    def codecs(self, key: ExpertSpec) -> tuple[str, ...]:
        """Return codecs in projection order; reject invalid and negative IDs."""
        layer, expert = key.layer, key.expert
        if (
            type(layer) is not int
            or type(expert) is not int
            or not 0 <= layer < self.spec.layers
            or not 0 <= expert < self.spec.experts
        ):
            raise ValueError("Expert ID is outside the model")
        return self.decisions[layer][expert]

    @property
    def q4_matrices(self) -> int:
        return sum(codecs.count("q4") for layer in self.decisions for codecs in layer)

    @property
    def weight_count(self) -> int:
        return len(self.spec.roles) * self.spec.layers * self.spec.experts * self.spec.width * self.spec.mid

    @property
    def payload_bytes(self) -> int:
        matrices = len(self.spec.roles) * self.spec.layers * self.spec.experts
        q4 = self.q4_matrices
        h64_bytes = matrix_bytes(self.spec.mid, self.spec.width, "h64")
        q4_bytes = matrix_bytes(self.spec.mid, self.spec.width, "q4")
        return (matrices - q4) * h64_bytes + q4 * q4_bytes

    @property
    def header_bytes(self) -> int:
        return _Q4_HEADER_BYTES * self.q4_matrices

    @property
    def expert_bytes(self) -> int:
        return self.payload_bytes + self.header_bytes

    @property
    def bpw(self) -> float:
        return 8 * self.expert_bytes / self.weight_count

    @property
    def payload_bpw(self) -> float:
        return 8 * self.payload_bytes / self.weight_count

    def as_dict(self) -> dict:
        """Return a JSON-safe, independently auditable storage summary."""
        q4 = self.q4_matrices
        shape = self.spec.mid, self.spec.width
        return {
            "policy": self.policy,
            "requested_bpw": self.requested_bpw,
            "bpw": self.bpw,
            "payload_bpw": self.payload_bpw,
            "payload_error_bpw": self.payload_bpw - self.requested_bpw,
            "expert_bytes": self.expert_bytes,
            "payload_bytes": self.payload_bytes,
            "header_bytes": self.header_bytes,
            "weight_count": self.weight_count,
            "q4_matrices": q4,
            "h64_matrices": len(self.spec.roles) * self.spec.layers * self.spec.experts - q4,
            "matrix_bytes": {
                "h64": matrix_bytes(*shape, "h64"),
                "q4": matrix_bytes(*shape, "q4") + _Q4_HEADER_BYTES,
            },
            "down_quota_per_layer": self.down_quota,
            "full_quota_per_layer": self.full_quota,
            "target_excludes_headers": True,
            "selection": "descending_count_then_ascending_expert_id_per_layer",
            "rounding": "nearest_representable_payload; ties_fewer_q4_matrices; "
            f"full_quota_nearest_upgraded_matrices_divided_by_{len(self.spec.roles) + 3}; ties_fewer_full",
            "cost_scope": "routed_expert_matrices_and_q4_headers",
            "decisions": {
                f"{layer}:{expert}": list(codecs)
                for layer, row in enumerate(self.decisions)
                for expert, codecs in enumerate(row)
            },
        }


def _validate(spec: ModelSpec, counts, config: QuantizationConfig) -> None:
    for name in ("layers", "experts", "width", "mid", "top_k"):
        value = getattr(spec, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Model {name} must be a positive integer")
    if spec.top_k > spec.experts or spec.width % 64 or spec.mid % 64:
        raise ValueError("Invalid top_k or dimensions not divisible by 64")
    if (
        not isinstance(counts, (list, tuple))
        or len(counts) != spec.layers
        or any(
            not isinstance(row, (list, tuple))
            or len(row) != spec.experts
            or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in row)
            for row in counts
        )
    ):
        raise ValueError("Expected one nonnegative integer count per layer and expert")
    if not isinstance(config.policy, str) or config.policy not in _POLICIES:
        raise ValueError(f"Unknown precision policy: {config.policy!r}")
    if (
        isinstance(config.bpw, bool)
        or not isinstance(config.bpw, Real)
        or not math.isfinite(config.bpw)
        or not 2.25 <= config.bpw <= 4.25
    ):
        raise ValueError("Target bpw must be finite and between 2.25 and 4.25")
    if config.policy != "explicit" and config.explicit is not None:
        raise ValueError("An explicit codec map requires the explicit policy")


def _explicit(spec: ModelSpec, mapping) -> tuple:
    expected = {f"{i}:{e}" for i in range(spec.layers) for e in range(spec.experts)}
    if not isinstance(mapping, dict) or set(mapping) != expected:
        raise ValueError("Explicit policy must name every expert exactly once as layer:expert")
    result = []
    for i in range(spec.layers):
        row = []
        for e in range(spec.experts):
            codecs = mapping[f"{i}:{e}"]
            if (
                not isinstance(codecs, (list, tuple))
                or len(codecs) != len(spec.roles)
                or any(not isinstance(codec, str) or codec not in ("h64", "q4") for codec in codecs)
            ):
                raise ValueError("Expected h64 or q4 for each projection in order")
            row.append(tuple(codecs))
        result.append(tuple(row))
    return tuple(result)


def _nearest_integer(value: Fraction, lower: int, upper: int) -> int:
    # Exact comparisons avoid binary floating-point or Python's round-to-even ties.
    floor = value.numerator // value.denominator
    candidates = {max(lower, min(upper, n)) for n in (floor, floor + 1)}
    return min(candidates, key=lambda n: (abs(value - n), n))


def _quotas(experts: int, target: Fraction, policy: str, roles: int) -> tuple[int, int]:
    ideal = (target - Fraction(9, 4)) * (roles * experts) / 2
    if policy == "mixed-down":
        if target > Fraction(9, 4) + Fraction(2, roles):
            raise ValueError("mixed-down target exceeds its down-only maximum")
        return _nearest_integer(ideal, 0, experts), 0

    # P down upgrades and F full upgrades cost P + (roles-1)*F matrices.
    # Among equal budgets, keep the same 4:1 target ratio of P to F.
    floor = ideal.numerator // ideal.denominator
    candidates = {max(0, min(roles * experts, floor + delta)) for delta in range(-2, 4)}
    choices = []
    for upgraded in candidates:
        low = max(0, (upgraded - experts + roles - 2) // (roles - 1))
        high = min(experts, upgraded // roles)
        if low <= high:
            full = _nearest_integer(Fraction(upgraded, roles + 3), low, high)
            choices.append((upgraded, full))
    upgraded, full = min(choices, key=lambda pair: (abs(ideal - pair[0]), pair[0]))
    return upgraded - (roles - 1) * full, full


def plan_precision(spec: ModelSpec, counts, config: QuantizationConfig) -> PrecisionPlan:
    """Allocate a fixed policy without model, checkpoint or runtime dependencies.

    Counts must cover all layers/experts, including zero-traffic experts.
    Uniform requires the H64 target of 2.25 bpw. Mixed policies use
    identical per-layer quotas, choosing the closest representable nominal
    budget (ties use fewer Q4 matrices).
    Explicit requires a complete map and treats bpw as reporting context;
    its codec decisions are authoritative.
    """
    _validate(spec, counts, config)
    roles = len(spec.roles)
    target = Fraction(str(config.bpw))
    if config.policy == "explicit":
        return PrecisionPlan(spec, config.policy, float(config.bpw), _explicit(spec, config.explicit))
    if config.policy == "uniform":
        if target != Fraction(9, 4):
            raise ValueError("uniform supports only the 2.25 bpw H64 target")
        codecs = ("h64",) * roles
        decisions = tuple(tuple(codecs for _ in range(spec.experts)) for _ in range(spec.layers))
        return PrecisionPlan(spec, config.policy, float(config.bpw), decisions, 0, 0)
    premium, full = _quotas(spec.experts, target, config.policy, roles)
    low = ("h64",) * roles
    down = tuple("q4" if role == "down" else "h64" for role in spec.roles)
    high = ("q4",) * roles
    decisions = []
    for row in counts:
        ranked = sorted(range(spec.experts), key=lambda e: (-int(row[e]), e))
        codecs = [low] * spec.experts
        for rank, expert in enumerate(ranked[:premium]):
            codecs[expert] = high if rank < full else down
        decisions.append(tuple(codecs))
    return PrecisionPlan(spec, config.policy, float(config.bpw), tuple(decisions), premium, full)
