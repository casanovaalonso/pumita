"""Offline adapter for the pinned Qwen4-35B-A3B BF16 snapshot.

Only NumPy and the installed pumita package are required. The source checkout's
teacher pipeline is an explicit, separate step; constructing this adapter never
downloads a model or collects activations.
"""

import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np

from pumita.calibration import swiglu_moments
from pumita.core import ExpertSpec, ModelSpec
from pumita.storage import digest, loads

from . import _captures, _shards

SPEC = ModelSpec(layers=40, experts=256, width=2048, mid=512, top_k=8)


def inspect_model(source: Path) -> ModelSpec:
    """Validate the model's actual config rather than infer geometry from a name."""
    config = loads((Path(source) / "config.json").read_bytes())
    if not isinstance(config, dict) or config.get("model_type") != "qwen4_moe":
        raise ValueError("Expected a Qwen4 MoE config.json")
    text = config.get("text_config")
    expected = dict(
        num_hidden_layers=SPEC.layers,
        num_experts=SPEC.experts,
        hidden_size=SPEC.width,
        moe_intermediate_size=SPEC.mid,
        num_experts_per_tok=SPEC.top_k,
        dtype="bfloat16",
    )
    try:
        _captures.require_fields(text, expected)
    except ValueError as exc:
        raise ValueError(f"Unsupported pinned Qwen4 BF16 geometry: {exc}") from exc
    return SPEC


def open_adapter(source, dataset=None, inventory=None):
    if not inventory or not dataset:
        raise ValueError("Qwen4 needs --inventory and --dataset with BF16 teacher captures")
    return Qwen4Adapter(source, inventory, dataset)


def _fingerprint(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class Qwen4Adapter:
    """Expose original expert order and actual BF16 teacher routed input rows.

    ``inventory`` is produced by ``qwen_bf16_shards.py``. ``captures`` contains
    ``layer-NN.json/.bf16/.ids`` from ``qwen_bf16_forward.py``. A subset of layers
    is valid; requesting an absent layer fails. Identity verification reads and
    hashes every supplied capture once, and can therefore be I/O intensive.
    """

    moments = staticmethod(swiglu_moments)

    spec = SPEC
    router_sha256 = _shards.ROUTER_SHA256

    def __init__(self, source: Path, inventory: Path, captures: Path | None = None):
        self.source = Path(source)
        self.inventory = Path(inventory)
        self.captures = None if captures is None else Path(captures)
        if inspect_model(self.source) != self.spec:
            raise ValueError("Unexpected Qwen4 model specification")
        self._inventory = _shards.load_inventory(self.source, self.inventory)
        self._source_metadata_stamps = {
            name: _shards._stamp(self.source / name) for name in ("config.json", _shards.INDEX)
        }
        self._identity = None
        self._capture_names = None
        self._capture_cache = None
        self._capture_stamps = {}
        self._frequencies = {}
        if self.captures is not None and not self.captures.is_dir():
            raise ValueError("BF16 capture directory does not exist")

    def _key(self, key):
        if (
            not isinstance(key, ExpertSpec)
            or type(key.layer) is not int
            or type(key.expert) is not int
            or not 0 <= key.layer < self.spec.layers
            or not 0 <= key.expert < self.spec.experts
        ):
            raise ValueError("Expected a valid Qwen4 ExpertSpec")

    def weights(self, key: ExpertSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return gate[mid,width], up[mid,width], down[width,mid] as float32."""
        self._key(key)
        gu, down, _router = _shards.layer_weights(self.source, self._inventory, key.layer)
        combined = _captures.bf16(gu[key.expert])
        result = (combined[: self.spec.mid], combined[self.spec.mid :], _captures.bf16(down[key.expert]))
        expected = (
            (self.spec.mid, self.spec.width),
            (self.spec.mid, self.spec.width),
            (self.spec.width, self.spec.mid),
        )
        if any(
            a.shape != shape or not np.isfinite(a).all() for a, shape in zip(result, expected, strict=True)
        ):
            raise ValueError("Invalid Qwen4 expert weights")
        return result

    def _paths(self, layer):
        return [self.captures / f"layer-{layer:02}{suffix}" for suffix in (".json", ".bf16", ".ids")]

    def _capture_layer(self, layer):
        if type(layer) is not int or not 0 <= layer < self.spec.layers:
            raise ValueError("Invalid Qwen4 layer")
        if self.captures is None:
            raise ValueError("Supply existing BF16 teacher captures to use activations")
        paths = self._paths(layer)
        try:
            stamps = [_shards._stamp(path) for path in paths]
        except FileNotFoundError as exc:
            raise ValueError(f"Missing BF16 teacher capture for layer {layer}") from exc
        if layer in self._capture_stamps and stamps != self._capture_stamps[layer]:
            raise ValueError(f"BF16 teacher capture changed at layer {layer}")
        if self._capture_cache is not None and self._capture_cache[0] == layer:
            return self._capture_cache[1:]
        x, ids, _meta = _captures.read_capture(
            self.captures,
            self._inventory,
            layer,
            tokens=_captures.TOKENS,
            width=self.spec.width,
            experts=self.spec.experts,
            top_k=self.spec.top_k,
        )
        if stamps != [_shards._stamp(path) for path in paths]:
            raise ValueError(f"BF16 teacher capture changed during validation at layer {layer}")
        record = loads(paths[0].read_bytes())
        rows = _captures.routed_rows(ids, experts=self.spec.experts, top_k=self.spec.top_k)
        counts = np.asarray([len(group) for group in rows], dtype=np.int64)
        self._capture_stamps[layer] = stamps
        self._frequencies[layer] = counts.tolist()
        self._capture_cache = (layer, x, rows, counts, record)
        return self._capture_cache[1:]

    def activations(self, key: ExpertSpec) -> np.ndarray:
        """Return float32 router inputs in token order, including empty experts."""
        self._key(key)
        x, rows, _counts, _record = self._capture_layer(key.layer)
        return _captures.bf16(x[rows[key.expert]])

    def counts(self, layer: int) -> list[int]:
        """Return independent per-expert route counts without expanding inputs."""
        if type(layer) is not int or layer not in self._frequencies:
            self._capture_layer(layer)
        elif [_shards._stamp(p) for p in self._paths(layer)] != self._capture_stamps[layer]:
            raise ValueError(f"BF16 teacher capture changed at layer {layer}")
        return self._frequencies[layer].copy()

    @property
    def provenance(self):
        # identity validates the inventory and every supplied capture first.
        if self.captures is None:
            raise ValueError("Publication requires a full set of BF16 teacher captures")
        identity = self.identity
        inv = self._inventory
        checkpoint = {name: item["sha256"] for name, item in inv["shards"].items()}
        checkpoint.update({"config.json": inv["config_sha256"], _shards.INDEX: inv["index_sha256"]})
        if _fingerprint(checkpoint) != _shards.CHECKPOINT_SHA256:
            raise ValueError("Checkpoint receipt does not match the pinned Qwen4 release")
        # Publication boundaries cannot trust the user-editable inventory or stamps.
        for name, expected in checkpoint.items():
            path = self.source / name
            before = _shards._stamp(path)
            if digest(path) != expected or _shards._stamp(path) != before:
                raise ValueError(f"{name}: checkpoint content disagrees with inventory")
        captures = {}
        for layer in range(self.spec.layers):
            _captures.read_capture(self.captures, inv, layer, tokens=_captures.TOKENS,
                                   width=self.spec.width, experts=self.spec.experts, top_k=self.spec.top_k)
            captures[layer] = loads(self._paths(layer)[0].read_bytes())
        source = {key: inv[key] for key in ("revision", "config_sha256", "index_sha256", "router_sha256")}
        source["shards"] = {key: value["sha256"] for key, value in inv["shards"].items()}
        if "qwen4-bf16:" + _fingerprint(dict(source=source, captures=captures)) != identity:
            raise ValueError("Capture content disagrees with calibration identity")
        if self.router_sha256 != inv["router_sha256"]:
            raise ValueError("Adapter router identity disagrees with verified checkpoint")
        return dict(checkpoint=checkpoint, router_sha256=inv["router_sha256"], capture_identity=identity)

    @property
    def identity(self) -> str:
        """Content identity, independent of cache location or filesystem stamps."""
        for name, record in self._inventory["shards"].items():
            if _shards._stamp(self.source / name) != record["stamp"]:
                raise ValueError(f"{name}: stale inventory")
        for name, stamp in self._source_metadata_stamps.items():
            if _shards._stamp(self.source / name) != stamp:
                raise ValueError(f"{name}: changed after inventory validation")
        names = None if self.captures is None else sorted(path.name for path in self.captures.glob("layer-*"))
        if self._identity is not None and names != self._capture_names:
            raise ValueError("BF16 teacher capture file set changed")
        for layer, stamps in self._capture_stamps.items():
            if [_shards._stamp(path) for path in self._paths(layer)] != stamps:
                raise ValueError(f"BF16 teacher capture changed at layer {layer}")
        if self._identity is None:
            inv = self._inventory
            source = {key: inv[key] for key in ("revision", "config_sha256", "index_sha256", "router_sha256")}
            source["shards"] = {key: value["sha256"] for key, value in inv["shards"].items()}
            captures = None
            if self.captures is not None:
                captures = {}
                for path in sorted(self.captures.glob("layer-*")):
                    match = re.fullmatch(r"layer-(\d{2})\.(json|bf16|ids)", path.name)
                    if not match or not 0 <= int(match[1]) < self.spec.layers:
                        raise ValueError(f"Unrecognized BF16 capture file: {path.name}")
                    layer = int(match[1])
                    if layer not in captures:
                        captures[layer] = self._capture_layer(layer)[3]
                if not captures:
                    raise ValueError("No BF16 teacher captures found")
            self._identity = "qwen4-bf16:" + _fingerprint(dict(source=source, captures=captures))
            self._capture_names = names
        return self._identity


__all__ = ["SPEC", "Qwen4Adapter", "inspect_model", "open_adapter"]
