"""Architecture-neutral NPZ interchange and a tiny deterministic MoE example."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from pumita.calibration import swiglu_moments

from ..core import ROLES, ModelSpec
from ..storage import atomic, canonical, digest, fingerprint, read


def array_spec(source: Path):
    description = read(source / "moe.json")
    if description.get("format") != "pumita-arrays-v1":
        raise ValueError("Unsupported array input")
    spec = ModelSpec(**description["spec"])
    if spec.roles != ROLES:
        raise ValueError("pumita-arrays-v1 requires SwiGLU gate/up/down")
    return spec


inspect_model = array_spec


def open_adapter(source, dataset=None, inventory=None):
    if inventory is not None:
        raise ValueError("Array inputs do not use --inventory")
    return ArrayAdapter(source, dataset or source)


class ArrayAdapter:
    """One file per expert plus a single shared input and routing array per layer."""

    moments = staticmethod(swiglu_moments)

    def __init__(self, source: Path, dataset: Path):
        self.spec = array_spec(source)
        self.source, self.dataset = source, dataset
        self._layer = None
        self._hashes = {
            path: digest(path)
            for path in (
                *(self._weights(k) for k in self.spec.keys()),
                *(self._capture(i) for i in range(self.spec.layers)),
            )
        }
        self._identity = fingerprint([asdict(self.spec), list(self._hashes.values())])

    @property
    def identity(self):
        for path, expected in self._hashes.items():
            if digest(path) != expected:
                raise ValueError(f"Changed data in {path}")
        return self._identity

    def _weights(self, key):
        return self.source / f"layer-{key.layer}" / f"expert-{key.expert}.npz"

    def _capture(self, layer):
        return self.dataset / f"routes-{layer}.npz"

    def _load(self, path, names):
        if digest(path) != self._hashes[path]:
            raise ValueError(f"Changed data in {path}")
        with np.load(path, allow_pickle=False) as data:
            return tuple(data[name] for name in names)

    def weights(self, key):
        return self._load(self._weights(key), ROLES)

    @staticmethod
    def _stamp(path):
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ino

    def _routes(self, layer):
        if self._layer == layer:
            path = self._capture(layer)
            if self._stamp(path) != self._route_stamp:
                raise ValueError(f"Changed data in {path}")
            return
        stamp = self._stamp(self._capture(layer))
        x, ids = self._load(self._capture(layer), ("inputs", "ids"))
        if self._stamp(self._capture(layer)) != stamp:
            raise ValueError("Changed capture during read")
        self._route_stamp = stamp
        if (
            x.ndim != 2
            or not len(x)
            or x.shape[1] != self.spec.width
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or ids.shape != (len(x), self.spec.top_k)
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= self.spec.experts
            or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
        ):
            raise ValueError(f"Invalid routes or activations in layer {layer}")
        self._layer, self._inputs, self._ids = layer, x, ids

    def counts(self, layer):
        self._routes(layer)
        return np.bincount(self._ids.ravel().astype(np.int64), minlength=self.spec.experts).tolist()

    def activations(self, key):
        self._routes(key.layer)
        return self._inputs[(self._ids == key.expert).any(axis=1)]


def example(directory: Path, spec=ModelSpec(2, 4, 256, 128, 2), *, seed=9070):
    """Write synthetic SwiGLU projections and teacher routes, without a model download."""
    if spec.roles != ROLES:
        raise ValueError("pumita-arrays-v1 requires SwiGLU gate/up/down")
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    for key in spec.keys():
        folder = directory / f"layer-{key.layer}"
        folder.mkdir(exist_ok=True)
        weights = {role: rng.normal(0, 0.03, spec.shape(role)).astype("f") for role in ROLES}
        np.savez(folder / f"expert-{key.expert}.npz", **weights)
    for i in range(spec.layers):
        x = rng.standard_normal((64, spec.width), dtype=np.float32)
        ids = np.argsort(rng.random((64, spec.experts)), axis=1)[:, : spec.top_k]
        np.savez(directory / f"routes-{i}.npz", inputs=x, ids=ids)
    atomic(directory / "moe.json", canonical(dict(format="pumita-arrays-v1", spec=asdict(spec))))
