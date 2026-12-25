"""Stream one expert at a time. Never reuse a receipt from a different run."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .calibration import moments, validate
from .core import ROLES, ExportManifest, ModelSpec, QuantizedExpert
from .policies import plan_precision
from .quantizers import matrix_bytes
from .storage import atomic, canonical, digest, fingerprint, read


def _path(key, role):
    return f"layers/{key.layer}/{key.expert}/{role}.bin"


def _verify(root, spec, key, record, codecs):
    if (record["layer"], record["expert"]) != (key.layer, key.expert) or set(record["matrices"]) != set(
        ROLES
    ):
        raise ValueError(f"Unexpected expert at {key}")
    for role, codec in zip(ROLES, codecs, strict=True):
        m = record["matrices"][role]
        rel = _path(key, role)
        path = root / rel
        size = matrix_bytes(*spec.shape(role), codec)
        if (
            m["path"] != rel
            or m["codec"] != codec
            or m["bytes"] != size
            or not path.resolve().is_relative_to(root.resolve())
            or path.stat().st_size != size
            or digest(path) != m["sha256"]
        ):
            raise ValueError(f"Invalid matrix at {rel}")


def verify_export(root: Path):
    data = read(root / "manifest.json")
    if data.get("format") != "pumita-moe-v1":
        raise ValueError("Unsupported MoE manifest")
    spec = ModelSpec(**data["spec"])
    run = read(root / "run.json")
    if (
        fingerprint(run) != data["fingerprint"]
        or run["precision"] != data["precision"]
        or run["calibration"]["spec"] != data["spec"]
        or run["table_sha256"] != data["table_sha256"]
        or run.get("router_sha256") != data.get("router_sha256")
    ):
        raise ValueError("Inconsistent run metadata")
    decisions = data["precision"]["decisions"]
    if len(decisions) != spec.layers * spec.experts:
        raise ValueError("Wrong number of precision decisions")
    for key, record in zip(spec.keys(), data["experts"], strict=True):
        receipt = read(root / f"layers/{key.layer}/{key.expert}/receipt.json")
        if receipt["expert"] != record or receipt["fingerprint"] != data["fingerprint"]:
            raise ValueError(f"Receipt mismatch at {key}")
        _verify(root, spec, key, record, decisions[f"{key.layer}:{key.expert}"])
    return data


def _encode(adapter, key, count, codecs, encoder, output):
    spec = adapter.spec
    w = tuple(np.asarray(a, dtype="f") for a in adapter.weights(key))
    for role, value in zip(ROLES, w, strict=True):
        if value.shape != spec.shape(role) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {role} weights at {key}")
    x = np.asarray(adapter.activations(key), dtype="f")
    if x.shape != (count, spec.width) or not np.isfinite(x).all():
        raise ValueError(f"Invalid routed inputs at {key}")
    g, h = moments(x, w[0], w[1])
    matrices = {}
    for role, weights, gram, codec in zip(ROLES, w, (g, g, h), codecs, strict=True):
        payload = encoder.encode(weights, gram, count, codec)
        if len(payload) != matrix_bytes(*spec.shape(role), codec):
            raise ValueError(f"Unexpected encoded size for {role}")
        stride = 18 if codec == "h64" else 34
        scales = np.frombuffer(payload, dtype="<u2")[:: stride // 2]
        if ((scales == 0) | (scales >= 0x7C00)).any():
            raise ValueError(f"Invalid FP16 scale for {role} at {key}")
        rel = _path(key, role)
        path = output / rel
        if not path.resolve().is_relative_to(output.resolve()):
            raise ValueError(f"Path outside output at {rel}")
        checksum = sha256(payload).hexdigest()
        if path.exists():
            if digest(path) != checksum:
                raise ValueError(f"Incomplete run has conflicting bytes at {rel}")
        else:
            atomic(path, payload)
        matrices[role] = dict(codec=codec, path=rel, sha256=checksum, bytes=len(payload))
    return QuantizedExpert(key.layer, key.expert, matrices)


def quantize(adapter, stats, config, encoder, output: Path, *, encoder_identity: str):
    """Quantize or resume. The caller binds the identity of the actual encoder and table."""
    spec = adapter.spec
    if spec != stats.spec or adapter.identity != stats.identity or not encoder_identity:
        raise ValueError("Model, captures or encoder identity mismatch")
    validate(stats)
    for layer in range(spec.layers):
        if list(adapter.counts(layer)) != stats.counts[layer]:
            raise ValueError(f"Calibration changed for layer {layer}")
    plan = plan_precision(spec, stats.counts, config)
    precision = plan.as_dict()
    router = getattr(adapter, "router_sha256", None)
    table_hash = encoder.table_sha256
    if len(table_hash) != 64 or any(c not in "0123456789abcdef" for c in table_hash):
        raise ValueError("Invalid encoder table hash")
    run = dict(
        table_sha256=table_hash,
        router_sha256=router,
        format="pumita-moe-v1",
        encoder=encoder_identity,
        numpy_version=np.__version__,
        calibration=asdict(stats),
        config=asdict(config),
        precision=precision,
    )
    signature = fingerprint(run)
    marker = output / "run.json"
    if marker.exists():
        if fingerprint(read(marker)) != signature:
            raise ValueError("Cannot resume a different job")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Expected an empty directory at {output}")
        atomic(marker, canonical(run))
    experts = []
    for key in spec.keys():
        codecs = plan.codecs(key)
        receipt = output / f"layers/{key.layer}/{key.expert}/receipt.json"
        if not receipt.resolve().is_relative_to(output.resolve()):
            raise ValueError("Receipt outside output")
        if receipt.exists():
            item = read(receipt)
            if item["fingerprint"] != signature:
                raise ValueError(f"Wrong receipt at {key}")
            _verify(output, spec, key, item["expert"], codecs)
            expert = QuantizedExpert(**item["expert"])
        else:
            expert = _encode(adapter, key, stats.counts[key.layer][key.expert], codecs, encoder, output)
            atomic(receipt, canonical(dict(fingerprint=signature, expert=asdict(expert))))
        experts.append(expert)
    if adapter.identity != stats.identity:
        raise ValueError("Model or captures changed during encoding")
    manifest = ExportManifest(spec, signature, precision, experts, table_hash, router)
    document = asdict(manifest)
    if router is None:
        del document["router_sha256"]
    atomic(output / "manifest.json", canonical(document))
    return manifest
