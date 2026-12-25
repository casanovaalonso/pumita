"""Verify the pinned Qwen4 BF16 snapshot offline and expose read-only HF expert rows.

The inventory is a local cache. Reuse a digest only for the same file identity,
size, modification time and HF revision/ETag. Delete the cache to force a rescan.
"""

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
INDEX = "model.safetensors.index.json"
SHARDS, LAYERS, EXPERTS, WIDTH, MID = 33, 40, 256, 2048, 512
# SHA-256 of blk.{0..39}.ffn_gate_inp.weight concatenated as raw BF16 rows
# from the STQ3 dense section verified by qwen_bf16_layer.router's pinned header.
ROUTER_SHA256 = "c643ba2fa27c94e0aa6aa9d232bf2814173c2782068279ea5ce93ea7981f5f14"


def _unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("duplicate JSON key")
    return data


def _etag(path):
    metadata = path.parent / ".cache/huggingface/download" / (path.name + ".metadata")
    if not path.is_file() or not metadata.is_file():
        return None
    revision, etag, _timestamp = metadata.read_text(encoding="utf-8").splitlines()
    if revision != REVISION:
        raise ValueError(f"{path.name}: wrong HF revision")
    return etag


def _small_file(path):
    etag = _etag(path)
    if etag is None:
        return None, None
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    # Git-tracked metadata uses a blob ID. LFS objects use a raw SHA-256.
    actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() if len(etag) == 40 else digest
    if actual != etag:
        raise ValueError(f"{path.name}: HF ETag mismatch")
    return json.loads(raw, object_pairs_hook=_unique), digest


def _stamp(path):
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]


def _digest(f):
    digest = hashlib.sha256()
    while chunk := f.read(8 << 20):
        digest.update(chunk)
    return digest.hexdigest()


def _shard(path, etag, cached):
    stamp = _stamp(path)
    with path.open("rb") as f:
        if cached.get("stamp") != stamp or cached.get("sha256") != etag:
            if _digest(f) != etag:
                raise ValueError(f"{path.name}: HF SHA-256 mismatch")
            f.seek(0)
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= min(100_000_000, stamp[2] - 8):
            raise ValueError(f"{path.name}: invalid safetensors header length")
        header = json.loads(f.read(size), object_pairs_hook=_unique)
    if _stamp(path) != stamp:
        raise ValueError(f"{path.name}: changed during verification")
    header.pop("__metadata__", None)
    end = 0
    tensors = {}
    for key, desc in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
        start, stop = desc["data_offsets"]
        shape = desc["shape"]
        width = {"BF16": 2, "F32": 4, "I64": 8, "I32": 4}.get(desc["dtype"])
        if (
            not width
            or not isinstance(shape, list)
            or not all(type(n) is int and n > 0 for n in shape)
            or type(start) is not int
            or type(stop) is not int
            or start != end
            or stop - start != width * math.prod(shape)
        ):
            raise ValueError(f"{path.name}: invalid type, shape or offsets for {key}")
        tensors[key] = {"file": path.name, "offset": 8 + size + start, "shape": shape, "dtype": desc["dtype"]}
        end = stop
    if not tensors or end + size + 8 != stamp[2]:
        raise ValueError(f"{path.name}: invalid safetensors payload length")
    return {"stamp": stamp, "sha256": etag, "payload_bytes": end}, tensors


def _save(out, data):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as f:
        temporary = Path(f.name)
        f.write(json.dumps(data, indent=2, sort_keys=True).encode())
    try:
        os.replace(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)


def _roles(layer):
    prefix = f"model.language_model.layers.{layer}.mlp."
    return {
        prefix + "experts.gate_up_proj": [EXPERTS, 2 * MID, WIDTH],
        prefix + "experts.down_proj": [EXPERTS, WIDTH, MID],
        prefix + "gate.weight": [EXPERTS, WIDTH],
    }


def _scan(root, out, *, refresh):
    previous = {}
    if out.exists():
        previous = json.loads(out.read_bytes(), object_pairs_hook=_unique)
        if (
            not isinstance(previous, dict)
            or previous.get("revision") != REVISION
            or not isinstance(previous.get("shards"), dict)
        ):
            raise ValueError("wrong inventory revision or file format")
    config, config_sha = _small_file(root / "config.json")
    required = {
        "num_hidden_layers": LAYERS,
        "num_experts": EXPERTS,
        "hidden_size": WIDTH,
        "moe_intermediate_size": MID,
        "num_experts_per_tok": 8,
        "dtype": "bfloat16",
    }
    if (
        not config
        or config.get("model_type") != "qwen4_moe"
        or any(config["text_config"].get(k) != v for k, v in required.items())
    ):
        raise ValueError("missing or incompatible Qwen4 BF16 config")
    inv = {
        "revision": REVISION,
        "config_sha256": config_sha,
        "complete": False,
        "shards": {},
        "tensors": {},
        "index_sha256": None,
    }
    names = [f"model-{i:05d}-of-{SHARDS:05d}.safetensors" for i in range(1, SHARDS + 1)]
    roles = {k: v for i in range(LAYERS) for k, v in _roles(i).items()}
    for name in names:
        path = root / name
        etag = _etag(path)
        if etag is None:
            continue
        cached = previous.get("shards", {}).get(name, {})
        if not refresh and (cached.get("stamp") != _stamp(path) or cached.get("sha256") != etag):
            raise ValueError(f"{name}: stale inventory")
        record, tensors = _shard(path, etag, cached)
        for key, desc in tensors.items():
            if key in inv["tensors"]:
                raise ValueError(f"duplicate tensor {key}")
            if key in roles and (desc["dtype"] != "BF16" or desc["shape"] != roles[key]):
                raise ValueError(f"unexpected BF16 geometry for {key}")
        inv["tensors"].update(tensors)
        inv["shards"][name] = record
        if refresh and cached != record:
            _save(out, inv)
            print(f"Verified {name}", flush=True)
    index, inv["index_sha256"] = _small_file(root / INDEX)
    if index is None:
        return inv
    weights = index["weight_map"]
    if set(weights.values()) != set(names) or not roles.keys() <= weights.keys():
        raise ValueError("incomplete shard or expert/router index")
    found = {key: desc["file"] for key, desc in inv["tensors"].items()}
    if found != {key: name for key, name in weights.items() if name in inv["shards"]}:
        raise ValueError("safetensors headers disagree with the model index")
    if len(inv["shards"]) == SHARDS:
        if sum(r["payload_bytes"] for r in inv["shards"].values()) != index["metadata"]["total_size"]:
            raise ValueError("model index total_size mismatch")
        routers = hashlib.sha256()
        for layer in range(LAYERS):
            _, _, router_key = _roles(layer)
            router = _map(root, inv, router_key)
            routers.update(router)
        if routers.hexdigest() != ROUTER_SHA256:
            raise ValueError("HF router weights or expert order disagree with STQ3")
        inv.update(complete=True, router_sha256=ROUTER_SHA256)
    return inv


def verify_inventory(root, out, partial=False):
    """Hash completed shards, resuming a local cache. Strict mode requires the whole model."""
    root, out = Path(root), Path(out)
    inv = _scan(root, out, refresh=True)
    _save(out, inv)
    if not partial and not inv["complete"]:
        raise ValueError("incomplete snapshot: missing shard, HF metadata or model index")
    return inv


def load_inventory(root, out):
    """Revalidate cached file identities, HF metadata and headers without rewriting the cache."""
    root, out = Path(root), Path(out)
    inv = _scan(root, out, refresh=False)
    if not inv["complete"] or inv != json.loads(out.read_bytes()):
        raise ValueError("incomplete or stale inventory")
    return inv


def _map(root, inv, key):
    desc = inv["tensors"][key]
    path = root / desc["file"]
    if _stamp(path) != inv["shards"][path.name]["stamp"]:
        raise ValueError(f"{path.name}: stale inventory")
    return np.memmap(path, mode="r", offset=desc["offset"], shape=tuple(desc["shape"]), dtype="<u2")


def layer_weights(root, inv, layer):
    """Return read-only (gate_up_proj, down_proj, gate.weight) in original expert order."""
    if (
        not inv.get("complete")
        or inv.get("revision") != REVISION
        or inv.get("router_sha256") != ROUTER_SHA256
        or not 0 <= layer < LAYERS
    ):
        raise ValueError("expected complete verified Qwen4 inventory and valid layer ID")
    return tuple(_map(Path(root), inv, key) for key in _roles(layer))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--partial", action="store_true", help="allow missing shards or index while downloading")
    args = ap.parse_args()
    try:
        inventory = verify_inventory(args.root, args.out, args.partial)
    except (OSError, ValueError, KeyError) as exc:
        ap.error(str(exc))
    print(f"{len(inventory['shards'])}/{SHARDS} shards verified, complete={inventory['complete']}")


if __name__ == "__main__":
    main()
