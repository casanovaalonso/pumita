"""Geometry and exchange types shared by all routed adapters."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np

ROLES = ("gate", "up", "down")


@dataclass(frozen=True)
class ExpertSpec:
    layer: int
    expert: int

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.layer, self.expert)):
            raise ValueError("Expert indices must be non-negative integers")


@dataclass(frozen=True)
class ModelSpec:
    layers: int
    experts: int
    width: int
    mid: int
    top_k: int
    roles: tuple[str, ...] = ROLES

    def __post_init__(self):
        if isinstance(self.roles, list):  # JSON arrays
            object.__setattr__(self, "roles", tuple(self.roles))
        if self.roles not in (ROLES, ("up", "down")):
            raise ValueError("Expected gate/up/down or up/down projections in order")
        dimensions = (self.layers, self.experts, self.width, self.mid, self.top_k)
        if any(type(v) is not int or v < 1 for v in dimensions):
            raise ValueError("Model dimensions must be positive integers")
        if self.top_k > self.experts:
            raise ValueError("top_k exceeds expert count")
        if any(v % 64 or v > 16384 for v in (self.width, self.mid)):
            raise ValueError("width and mid must be multiples of 64 up to 16384")

    def keys(self):
        for layer in range(self.layers):
            for expert in range(self.experts):
                yield ExpertSpec(layer, expert)

    def shape(self, role):
        if role not in self.roles:
            raise ValueError(f"Unknown projection {role}")
        return (self.width, self.mid) if role == "down" else (self.mid, self.width)


@dataclass(frozen=True)
class QuantizationConfig:
    policy: str = "uniform"
    bpw: float = 2.25
    explicit: dict | None = None


@dataclass(frozen=True)
class CalibrationStats:
    spec: ModelSpec
    identity: str
    counts: list[list[int]]
    usage: str = "experimental"
    provenance: dict | None = None


class RoutingSource(Protocol):
    """Calibration only needs the routing counts and the identity of their source."""

    spec: ModelSpec
    identity: str

    def counts(self, layer: int) -> list[int]: ...


class Adapter(RoutingSource, Protocol):
    def activations(self, key: ExpertSpec) -> "np.ndarray": ...
    def weights(self, key: ExpertSpec) -> tuple["np.ndarray", ...]: ...
    def moments(self, x: "np.ndarray", weights: tuple) -> tuple["np.ndarray", ...]: ...


@dataclass(frozen=True)
class QuantizedExpert:
    layer: int
    expert: int
    matrices: dict


@dataclass(frozen=True)
class ExportManifest:
    spec: ModelSpec
    fingerprint: str
    precision: dict
    experts: list[QuantizedExpert]
    table_sha256: str
    router_sha256: str | None = None
    format: str = "pumita-moe-v1"
    usage: str = "experimental"
