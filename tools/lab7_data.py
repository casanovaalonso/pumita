"""Load original layer-7 activations and their verified calibration/DEV provenance."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

if __package__:
    # Existing Vulkan and evaluation modules also support direct tools/ execution.
    from . import vk_engine as _vk_engine
else:
    import vk_engine as _vk_engine

LAYER = 7
KEYS = ("z", "ids", "g")
CAPTURE_PINS = {
    4: "386c423351028416d64d30484e1448fbd44996881423864f8ab551d4e7383180",
    16: "c5e655459ab344a254cc63423ad43c86df160c732872bb3123347ef226de56e4",
}


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_bytes())


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _arrays(path, prefix):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(KEYS):
            raise ValueError(f"Unexpected trace fields: {path}")
        arrays = tuple(archive[k] for k in KEYS)
    z, ids, g = arrays
    if (z.shape != (*prefix, 768) or ids.shape != (*prefix, 10)
            or g.shape != ids.shape or z.dtype != np.dtype("<f4")
            or g.dtype != np.dtype("<f4") or ids.dtype != np.dtype("<i4")
            or not np.isfinite(z).all() or not np.isfinite(g).all()
            or not np.any(z, axis=-1).all()
            or np.any((ids < 0) | (ids >= 512))
            or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)
            or np.any(g < 0) or not np.allclose(g.sum(-1), 3.16, atol=2e-6, rtol=0)):
        raise ValueError(f"Invalid trace data: {path}")
    return arrays


def _calibration(base, factor, dev):
    scale = base / "build" / "scale"
    directory = scale / f"x{factor}"
    capture_path = directory / "capture.json"
    capture_hash = _sha(capture_path)
    if capture_hash != CAPTURE_PINS[factor]:
        raise ValueError("Frozen calibration capture changed")
    capture = _json(capture_path)
    provenance = capture["provenance"]
    sources_path = directory / "sources.json"
    sources = _json(sources_path)
    docs = _json(directory / "cal.json")
    if (capture["sources"] != _sha(sources_path) or capture["corpus"] != _digest(docs)
            or sources["calibration"] != _digest(docs) or sources["evaluation"] != _digest(dev)
            or len(docs) != 9 * factor or len(capture["batches"]) * 18 != len(docs)):
        raise ValueError("Calibration corpus or batch count changed")
    batches, hashes = [], []
    for start, expected in enumerate(capture["batches"]):
        batch = docs[start * 18:(start + 1) * 18]
        binding = dict(corpus=_digest(batch), engine=_digest(provenance))
        folder = scale / "traces" / _digest(binding)
        stamp = folder / "capture.json"
        if _sha(stamp) != expected:
            raise ValueError(f"Frozen capture batch changed: {folder}")
        record = _json(stamp)
        trace = folder / f"{LAYER}.npz"
        actual = _sha(trace)
        if record["identity"] != binding or record["layers"][str(LAYER)] != actual:
            raise ValueError(f"Frozen layer trace changed: {trace}")
        batches.append(_arrays(trace, (18, 384)))
        hashes.append(actual)
    return docs, batches, dict(capture=capture_hash, traces=hashes, corpus=capture["corpus"])


def _dev_corpus(base):
    english = base / "build" / "h64-english"
    pins = base / "results" / "english"
    docs = _json(english / "dev.json")
    redacted = pins / "inputs-redacted.json"
    currents = [dict(id=d["id"], source=d["source"], domain=d["domain"],
                     tokens_sha256=_digest(d["tokens"])) for d in docs]
    control = _sha(pins / "manifest.json")
    if (currents != _json(redacted)["docs"] or len(docs) != 16
            or any(len(d["tokens"]) != 128 for d in docs)
            or control != _sha(english / "manifest.json")):
        raise ValueError("Independent English DEV corpus changed")
    return docs, dict(corpus=_digest(docs), redacted=_sha(redacted), control=control)


def _check_routes(base, docs, ids, gates):
    # The published lab inputs pin the legacy route binaries independently.
    pin = _json(base / "results" / "lab7" / "inputs.json")["traces"]["dev"]["alignment"]
    directory = base / "build" / "scale-dev"
    legacy = directory.exists()
    if not legacy:
        # A fresh v2 capture has a different config hash. The model outputs
        # and corresponding document order must still match the pinned oracle.
        directory = base / "build" / "scale-dev-v2"
    config_path = directory / "input.json"
    config_hash = _sha(config_path)
    if (legacy and config_hash != pin["config"]) or _json(config_path)["docs"] != docs:
        raise ValueError("Original DEV score documents changed")
    layer_index = _vk_engine.MOE.index(LAYER)
    width = 262144 + 28 * 20
    first = 262144 + layer_index * 20
    hashes = []
    for j, (doc, expected) in enumerate(zip(docs, pin["scores"], strict=True)):
        path = directory / f"{j}.bin"
        if _sha(path) != expected:
            raise ValueError(f"Original DEV score binary changed: {path}")
        count = len(doc["tokens"])
        if path.stat().st_size != count * width * 4:
            raise ValueError(f"Invalid route record size: {path}")
        data = np.memmap(path, dtype="<f4", mode="r", shape=(count, width))
        # Score rows start at BOS. Trace rows start at the first content token.
        oracle = data[1:, first:first + 20]
        np.testing.assert_array_equal(ids[j, :-1], oracle[:, :10])
        np.testing.assert_array_equal(gates[j, :-1], oracle[:, 10:])
        hashes.append(expected)
        del oracle, data
    alignment = dict(config=config_hash, scores=hashes, aligned_tokens=sum(map(len, ids)) - len(ids))
    if alignment != dict(pin,config=config_hash):
        raise ValueError("Original DEV score alignment changed")
    return alignment


def _capture_dev(base, docs, path):
    from capture28 import GPU, MODEL
    from resident import LENGTH, Resident

    model_manifest = base / "results" / "domain" / "model_sha256.json"
    for shard, expected in _json(model_manifest).items():
        if _sha(MODEL / shard) != expected:
            raise ValueError(f"Original checkpoint shard changed: {shard}")
    padded = [dict(d, tokens=d["tokens"] + [d["tokens"][-1]] * (LENGTH - 1 - len(d["tokens"])))
              for d in docs]
    with Resident(MODEL, GPU, LENGTH) as engine:
        for i, *arrays in engine.batch(padded):
            if i == LAYER:
                np.savez(path, **{k: a[:, :len(docs[0]["tokens"])] for k, a in zip(KEYS, arrays)})
                return
    raise RuntimeError("Resident did not emit layer 7")


def _dev_trace(base, docs, cache, binding):
    from capture28 import GPU, MODEL

    model_manifest = base / "results" / "domain" / "model_sha256.json"
    paths = [Path(__file__), base / "tools" / "resident.py", base / "tools" / "vk_engine.py",
             base / "build" / "Release" / "nano_vulkan.dll", MODEL / "tekken.json",
             MODEL / "params.json", MODEL / "consolidated.safetensors.index.json",
             *sorted((base / "build").glob("*.spv"))]
    binding = dict(binding, layer=LAYER, gpu=GPU, model=_sha(model_manifest),
                   files={p.name: _sha(p) for p in paths}, protocol="resident-padded-no-bos")
    folder = cache / _digest(binding)
    trace, stamp = folder / "dev.npz", folder / "dev.json"
    folder.mkdir(parents=True, exist_ok=True)
    shape = (len(docs), len(docs[0]["tokens"]))
    if not stamp.exists():
        with TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / "dev.npz"
            _capture_dev(base, docs, path)
            z, ids, g = _arrays(path, shape)
            alignment = _check_routes(base, docs, ids, g)
            record = dict(binding=binding, sha256=_sha(path), alignment=alignment)
            manifest = Path(temp) / "dev.json"
            manifest.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
            path.replace(trace)
            manifest.replace(stamp)
    record = _json(stamp)
    if record["binding"] != binding or record["sha256"] != _sha(trace):
        raise ValueError("Cached DEV trace provenance changed")
    return _arrays(trace, shape), record


def _flatten(batches):
    return tuple(torch.from_numpy(np.concatenate([a.reshape(-1, a.shape[-1]) for a in values]))
                 for values in zip(*batches))


def load(base: Path, factor: int, cache: Path):
    """Return (cal, dev, dev_documents, identity) with document-major CPU tensors."""
    from eval28 import validate

    if factor not in CAPTURE_PINS:
        raise ValueError("Calibration factor must be 4 or 16")
    base = base.resolve()
    if base != _vk_engine.ROOT:
        raise ValueError("Run with tools from the main checkout containing the Vulkan build")
    docs, dev_binding = _dev_corpus(base)
    calibration, batches, cal_binding = _calibration(base, factor, docs)
    validate(docs, calibration)
    arrays, dev_identity = _dev_trace(base, docs, cache, dev_binding)
    identity = dict(layer=LAYER, factor=factor, calibration=cal_binding, dev=dev_identity)
    return _flatten(batches), _flatten([arrays]), docs, identity
