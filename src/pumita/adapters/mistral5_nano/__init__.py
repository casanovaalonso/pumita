"""Offline routed-expert adapter for the official Mistral 5 Nano preview.

This reads the already quantized MXFP4 source. It neither recovers original
BF16 weights nor runs the model's hybrid attention, shared experts or MTP head.
"""

import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from pumita.core import ExpertSpec, ModelSpec
from pumita.storage import atomic, canonical, digest, fingerprint, read

from . import _release as release
from ._native import dequantize_mxfp4, header, stamp

SPEC = ModelSpec(layers=28, experts=512, width=768, mid=4096, top_k=10, roles=("up", "down"))
CAPTURE_FORMAT = "pumita-mistral5-nano-capture-v1"
INPUT_BOUNDARY = "routed_expert_down_proj.output"


def _require(record, expected):
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")
    for key, value in expected.items():
        if type(record.get(key)) is not type(value) or record[key] != value:
            raise ValueError(f"Missing or mismatched {key}")


def _metadata(source: Path):
    params, index = source / release.PARAMS, source / release.INDEX
    if digest(params) != release.PARAMS_SHA256:
        raise ValueError("params.json does not match the pinned Mistral 5 Nano preview")
    config = read(params)
    _require(
        config,
        dict(
            dim=release.HIDDEN_WIDTH,
            n_layers=release.SUBLAYERS,
            ffn_type="squared_relu",
            squared_relu_tanh_clamp_scale=release.CLAMP,
        ),
    )
    _require(
        config.get("moe"),
        dict(
            num_experts=SPEC.experts,
            num_experts_per_tok=SPEC.top_k,
            expert_hidden_dim=SPEC.mid,
            expert_latent_dim=SPEC.width,
            experts_fake_quant="mxfp4",
            num_shared_experts=1,
        ),
    )
    _require(config.get("converted"), dict(PackMxfp4RoutedExperts=True))
    if digest(index) != release.INDEX_SHA256:
        raise ValueError("Safetensors index does not match the pinned Mistral 5 Nano preview")
    inventory = read(index)
    _require(inventory.get("metadata"), dict(total_size=release.PAYLOAD_BYTES))
    weights = inventory.get("weight_map")
    if (
        not isinstance(weights, dict)
        or set(weights.values()) != set(release.SHARDS)
        or any(not isinstance(key, str) or not isinstance(value, str) for key, value in weights.items())
    ):
        raise ValueError("Invalid Mistral 5 Nano shard mapping")
    expected = {
        f"layers.{layer}.experts.{expert}.{role}.{suffix}"
        for layer in release.PHYSICAL_LAYER_IDS
        for expert in range(SPEC.experts)
        for role in ("w1", "w2")
        for suffix in ("weight", "weight_scale")
    }
    routed = {key for key in weights if re.match(r"^layers\.\d+\.experts\.", key)}
    if routed != expected or len(release.PHYSICAL_LAYER_IDS) != SPEC.layers:
        raise ValueError("Incomplete or unexpected Mistral 5 Nano routed expert index")
    for layer in release.PHYSICAL_LAYER_IDS:
        if (
            not {
                f"layers.{layer}.{key}"
                for key in (
                    "gate.weight",
                    "router_biases",
                    "routed_expert_down_proj.weight",
                    "routed_expert_norm.weight",
                    "routed_expert_up_proj.weight",
                )
            }
            <= weights.keys()
        ):
            raise ValueError("Missing Mistral 5 Nano routing or latent projection metadata")
    return inventory


def inspect_model(source: Path) -> ModelSpec:
    """Inspect pinned native params/index metadata without opening any weights."""
    _metadata(Path(source))
    return SPEC


def open_adapter(source: Path, dataset: Path | None = None, inventory=None):
    """Registry factory; Mistral uses its pinned native index, not Qwen inventory."""
    if inventory is not None:
        raise ValueError("Mistral 5 Nano does not use a Qwen inventory")
    if dataset is None:
        raise ValueError("Mistral 5 Nano needs existing real teacher captures via --dataset")
    return Mistral5NanoAdapter(source, dataset)


def _validate_arrays(inputs, ids, spec):
    inputs, ids = np.asarray(inputs), np.asarray(ids)
    if (
        inputs.dtype != np.float32
        or inputs.ndim != 2
        or inputs.shape[1] != spec.width
        or inputs.shape[0] == 0
        or not np.isfinite(inputs).all()
    ):
        raise ValueError("Expected finite float32 captured latent inputs [tokens,width]")
    if (
        ids.dtype.kind not in "iu"
        or ids.shape != (len(inputs), spec.top_k)
        or ids.min() < 0
        or ids.max() >= spec.experts
    ):
        raise ValueError("Invalid captured teacher expert IDs")
    if (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError("Captured teacher routes contain duplicate IDs")
    return inputs, ids


def _teacher(teacher):
    if not isinstance(teacher, dict) or any(
        not isinstance(teacher.get(key), str) or not teacher[key]
        for key in ("implementation", "revision", "dtype")
    ):
        raise ValueError("Teacher provenance needs implementation, revision and dtype")
    corpus = teacher.get("corpus_sha256")
    if not isinstance(corpus, str) or not re.fullmatch(r"[a-f0-9]{64}", corpus):
        raise ValueError("Expected lowercase calibration corpus SHA256")
    canonical(teacher)


def write_capture(
    dataset: Path,
    layer: int,
    inputs: np.ndarray,
    expert_ids: np.ndarray,
    *,
    source_identity: str,
    teacher: dict,
) -> Path:
    """Write supplied real teacher inputs/routes; never infer or synthesize them.

    Layer IDs are compact MoE ordinals, not physical transformer sublayer IDs.
    Convert a teacher's latent input to CPU float32 without changing its values.
    Record actual selected route IDs from the same forward pass.
    """
    if type(layer) is not int or not 0 <= layer < SPEC.layers:
        raise ValueError("Invalid Mistral 5 Nano MoE layer ordinal")
    if not isinstance(source_identity, str) or not re.fullmatch(
        r"mistral5-nano:[0-9a-f]{64}", source_identity
    ):
        raise ValueError("Expected the adapter's verified source_identity")
    inputs, ids = _validate_arrays(inputs, expert_ids, SPEC)
    _teacher(teacher)
    dataset = Path(dataset)
    dataset.mkdir(parents=True, exist_ok=True)
    stem = dataset / f"layer-{layer:02}"
    paths = [stem.with_suffix(suffix) for suffix in (".inputs.npy", ".ids.npy", ".json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Capture already exists; choose a fresh dataset directory")
    records = []
    for array in (np.asarray(inputs, dtype="<f4"), np.asarray(ids, dtype="<i4")):
        stream = BytesIO()
        np.save(stream, array, allow_pickle=False)
        records.append(stream.getvalue())
    counts = np.bincount(ids.ravel().astype(np.int64), minlength=SPEC.experts).tolist()
    receipt = dict(
        format=CAPTURE_FORMAT,
        revision=release.REVISION,
        source_identity=source_identity,
        layer=layer,
        physical_layer=release.PHYSICAL_LAYER_IDS[layer],
        tokens=len(inputs),
        width=SPEC.width,
        top_k=SPEC.top_k,
        input_boundary=INPUT_BOUNDARY,
        teacher=teacher,
        inputs_sha256=sha256(records[0]).hexdigest(),
        ids_sha256=sha256(records[1]).hexdigest(),
        counts=counts,
    )
    for path, data in zip(paths[:2], records, strict=True):
        atomic(path, data)
    atomic(paths[2], canonical(receipt))
    return paths[2]


class Mistral5NanoAdapter:
    """One MXFP4 up/down pair per routed expert, with real captured latent inputs.

    All four local source shards are hashed on first weight/identity access,
    then guarded by file identity/size/mtime for this adapter's lifetime. This
    deliberately avoids an implicit persistent trust cache or source writes.
    """

    spec = SPEC

    def __init__(self, source: Path, dataset: Path | None = None):
        self.source = Path(source)
        self.dataset = None if dataset is None else Path(dataset)
        self.physical_layer_ids = release.PHYSICAL_LAYER_IDS
        self._index = _metadata(self.source)
        self._tensors = {}
        payload = 0
        names = [release.PARAMS, release.INDEX, *release.SHARDS]
        self._stamps = {name: stamp(self.source / name) for name in names}
        for name, expected in release.SHARDS.items():
            tensors, size = header(self.source / name, expected)
            if self._tensors.keys() & tensors.keys():
                raise ValueError("Duplicate safetensors tensor across source shards")
            self._tensors.update(tensors)
            payload += size
        if {key: value["file"] for key, value in self._tensors.items()} != self._index[
            "weight_map"
        ] or payload != release.PAYLOAD_BYTES:
            raise ValueError("Safetensors headers disagree with the native model index")
        for physical in self.physical_layer_ids:
            for expert in range(self.spec.experts):
                for role, shape in (
                    ("w1", (self.spec.mid, self.spec.width)),
                    ("w2", (self.spec.width, self.spec.mid)),
                ):
                    for suffix, stored in (
                        ("weight", (shape[0], shape[1] // 2)),
                        ("weight_scale", (shape[0], shape[1] // 32)),
                    ):
                        key = f"layers.{physical}.experts.{expert}.{role}.{suffix}"
                        _require(self._tensors[key], dict(dtype="U8", shape=list(stored)))
        self._source_identity = None
        self._identity = None
        self._capture_cache = None
        self._capture_run = None
        self._capture_stamps = {}
        self._capture_names = None
        if self.dataset is not None and not self.dataset.is_dir():
            raise ValueError("Mistral 5 Nano teacher dataset directory does not exist")

    def _unchanged(self):
        try:
            changed = any(stamp(self.source / name) != old for name, old in self._stamps.items())
        except FileNotFoundError as exc:
            raise ValueError("Mistral 5 Nano source file disappeared") from exc
        if changed:
            raise ValueError("Mistral 5 Nano source changed after validation")

    @property
    def source_identity(self) -> str:
        """Verified content identity of all source files, without calibration."""
        self._unchanged()
        if self._source_identity is None:
            for name, expected in release.SHARDS.items():
                if digest(self.source / name) != expected[1]:
                    raise ValueError(f"{name}: source shard SHA256 mismatch")
            self._unchanged()
            self._source_identity = "mistral5-nano:" + fingerprint(
                dict(
                    revision=release.REVISION,
                    params=release.PARAMS_SHA256,
                    index=release.INDEX_SHA256,
                    shards={name: row[1] for name, row in release.SHARDS.items()},
                )
            )
        return self._source_identity

    def _key(self, key):
        if (
            not isinstance(key, ExpertSpec)
            or type(key.layer) is not int
            or type(key.expert) is not int
            or not 0 <= key.layer < self.spec.layers
            or not 0 <= key.expert < self.spec.experts
        ):
            raise ValueError("Expected a valid Mistral 5 Nano ExpertSpec")

    def _map(self, key):
        desc = self._tensors[key]
        return np.memmap(
            self.source / desc["file"],
            mode="r",
            offset=desc["offset"],
            shape=tuple(desc["shape"]),
            dtype=np.uint8,
        )

    def weights(self, key: ExpertSpec) -> tuple[np.ndarray, np.ndarray]:
        """Return reconstructed float32 up[mid,width], down[width,mid]."""
        self._key(key)
        self.source_identity
        prefix = f"layers.{self.physical_layer_ids[key.layer]}.experts.{key.expert}."
        result = tuple(
            dequantize_mxfp4(self._map(prefix + role + ".weight"), self._map(prefix + role + ".weight_scale"))
            for role in ("w1", "w2")
        )
        self._unchanged()
        return result

    def moments(self, x, weights) -> tuple[np.ndarray, np.ndarray]:
        """FP32 second moments using this model's tanh-clamped squared ReLU.

        These are the quantization objective on reconstructed inputs/weights,
        with FP32 intermediates. They do not claim BF16 teacher bit parity.
        """
        x = np.asarray(x)
        if (
            x.dtype != np.float32
            or x.ndim != 2
            or x.shape[1] != self.spec.width
            or not np.isfinite(x).all()
            or len(weights) != 2
        ):
            raise ValueError("Invalid Mistral 5 Nano moment inputs")
        up, down = map(np.asarray, weights)
        if any(
            value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all()
            for value, shape in (
                (up, (self.spec.mid, self.spec.width)),
                (down, (self.spec.width, self.spec.mid)),
            )
        ):
            raise ValueError("Invalid Mistral 5 Nano moment weights")
        if len(x) == 0:
            return np.eye(self.spec.width, dtype=np.float32), np.eye(self.spec.mid, dtype=np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            hidden = x @ up.T
            hidden = np.maximum(release.CLAMP * np.tanh(hidden / release.CLAMP), 0)
            hidden *= hidden
            result = (x.T @ x, hidden.T @ hidden)
        if any(not np.isfinite(value).all() for value in result):
            raise ValueError("Nonfinite Mistral 5 Nano second moments")
        return result

    def _paths(self, layer):
        return [self.dataset / f"layer-{layer:02}{suffix}" for suffix in (".json", ".inputs.npy", ".ids.npy")]

    def _capture_layer(self, layer):
        if type(layer) is not int or not 0 <= layer < self.spec.layers:
            raise ValueError("Invalid Mistral 5 Nano MoE layer ordinal")
        if self.dataset is None:
            raise ValueError("Supply real Mistral 5 Nano teacher captures with --dataset")
        self._unchanged()
        paths = self._paths(layer)
        try:
            stamps = [stamp(path) for path in paths]
        except FileNotFoundError as exc:
            raise ValueError(f"Missing Mistral 5 Nano teacher capture for MoE layer {layer}") from exc
        if layer in self._capture_stamps and stamps != self._capture_stamps[layer]:
            raise ValueError("Mistral 5 Nano teacher capture changed")
        if self._capture_cache is not None and self._capture_cache[0] == layer:
            return self._capture_cache[1:]
        record = read(paths[0])
        _require(
            record,
            dict(
                format=CAPTURE_FORMAT,
                revision=release.REVISION,
                source_identity=self.source_identity,
                layer=layer,
                physical_layer=self.physical_layer_ids[layer],
                width=self.spec.width,
                top_k=self.spec.top_k,
                input_boundary=INPUT_BOUNDARY,
            ),
        )
        _teacher(record.get("teacher"))
        _require(record, dict(inputs_sha256=digest(paths[1]), ids_sha256=digest(paths[2])))
        inputs = np.load(paths[1], mmap_mode="r", allow_pickle=False)
        ids = np.load(paths[2], mmap_mode="r", allow_pickle=False)
        inputs, ids = _validate_arrays(inputs, ids, self.spec)
        _require(record, dict(tokens=len(inputs)))
        counts = np.bincount(ids.ravel().astype(np.int64), minlength=self.spec.experts)
        _require(record, dict(counts=counts.tolist()))
        rows = np.argsort(ids, axis=None, kind="stable") // self.spec.top_k
        rows = np.split(rows, counts.cumsum()[:-1])
        if stamps != [stamp(path) for path in paths]:
            raise ValueError("Mistral 5 Nano teacher capture changed during validation")
        self._capture_stamps[layer] = stamps
        run = (canonical(record["teacher"]), len(inputs))
        if self._capture_run is not None and run != self._capture_run:
            raise ValueError("Inconsistent teacher, calibration corpus or token count across layers")
        self._capture_run = run
        self._capture_cache = (layer, inputs, rows, counts, record)
        return self._capture_cache[1:]

    def counts(self, layer: int) -> list[int]:
        return self._capture_layer(layer)[2].tolist()

    def activations(self, key: ExpertSpec) -> np.ndarray:
        self._key(key)
        inputs, rows, _counts, _record = self._capture_layer(key.layer)
        return np.array(inputs[rows[key.expert]], dtype=np.float32, copy=True)

    @property
    def identity(self) -> str:
        source = self.source_identity
        names = None if self.dataset is None else sorted(path.name for path in self.dataset.glob("layer-*"))
        if self._identity is not None and names != self._capture_names:
            raise ValueError("Mistral 5 Nano teacher capture file set changed")
        for layer, old in self._capture_stamps.items():
            if [stamp(path) for path in self._paths(layer)] != old:
                raise ValueError("Mistral 5 Nano teacher capture changed")
        if self._identity is None:
            records = None
            if self.dataset is not None:
                records = {}
                for name in names:
                    match = re.fullmatch(r"layer-(\d{2})\.(json|inputs\.npy|ids\.npy)", name)
                    if not match or not 0 <= int(match[1]) < self.spec.layers:
                        raise ValueError(f"Unrecognized Mistral 5 Nano capture file {name}")
                    layer = int(match[1])
                    if layer not in records:
                        records[layer] = self._capture_layer(layer)[3]
                if not records:
                    raise ValueError("No Mistral 5 Nano teacher captures found")
            self._identity = "mistral5-nano-run:" + fingerprint(dict(source=source, captures=records))
            self._capture_names = names
        return self._identity


__all__ = [
    "SPEC",
    "Mistral5NanoAdapter",
    "inspect_model",
    "open_adapter",
    "write_capture",
    "dequantize_mxfp4",
]
