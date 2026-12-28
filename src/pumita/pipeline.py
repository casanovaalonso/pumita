"""Stream bounded batches of experts. Never reuse a receipt from a different run."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .calibration import validate
from .core import (
    CalibrationStats,
    ExportManifest,
    ModelSpec,
    QuantizationConfig,
    QuantizedExpert,
)
from .policies import plan_precision
from .provenance import BLOCK_FORMAT, encoder_receipt, validate_run
from .quantizers import matrix_bytes
from .storage import atomic, canonical, digest, fingerprint, read


def _path(key, role):
    return f"layers/{key.layer}/{key.expert}/{role}.bin"


def _check_scales(payload, codec, location):
    stride = 18 if codec == "h64" else 34
    scales = np.frombuffer(payload, dtype="<u2")[:: stride // 2]
    if ((scales == 0) | (scales >= 0x7C00)).any():
        raise ValueError(f"Invalid matrix at {location}: invalid FP16 scale")


def _verify(root, spec, key, record, codecs):
    if (
        type(record["layer"]) is not int
        or type(record["expert"]) is not int
        or (record["layer"], record["expert"]) != (key.layer, key.expert)
        or set(record["matrices"]) != set(spec.roles)
    ):
        raise ValueError(f"Unexpected expert at {key}")
    for role, codec in zip(spec.roles, codecs, strict=True):
        m = record["matrices"][role]
        rel = _path(key, role)
        path = root / rel
        size = matrix_bytes(*spec.shape(role), codec)
        if (
            m["path"] != rel
            or m["codec"] != codec
            or type(m["bytes"]) is not int
            or m["bytes"] != size
            or not path.resolve().is_relative_to(root.resolve())
            or path.stat().st_size != size
        ):
            raise ValueError(f"Invalid matrix at {rel}")
        # Bound host memory and check scales in the same pass as SHA-256.
        hasher = sha256()
        stride = 18 if codec == "h64" else 34
        with path.open("rb") as stream:
            remaining = size
            while remaining:
                n = min(remaining, 65536 * stride)
                chunk = stream.read(n)
                if len(chunk) != n:
                    raise ValueError(f"Invalid matrix at {rel}")
                hasher.update(chunk)
                _check_scales(chunk, codec, rel)
                remaining -= n
            if stream.read(1) or hasher.hexdigest() != m["sha256"]:
                raise ValueError(f"Invalid matrix at {rel}")


def verify_export(root: Path, *, publishable=False):
    data = read(root / "manifest.json")
    if not isinstance(data, dict) or data.get("format") != "pumita-moe-v1":
        raise ValueError("Unsupported MoE manifest")
    spec = ModelSpec(**data["spec"])
    run = read(root / "run.json")
    if not isinstance(run, dict) or run.get("usage", "experimental") not in ("experimental", "publishable"):
        raise ValueError("Invalid run metadata")
    if publishable or run.get("usage") == "publishable":
        validate_run(run)
    if data.get("usage", "experimental") != run.get("usage", "experimental"):
        raise ValueError("Manifest usage disagrees with run")
    if (
        fingerprint(run) != data["fingerprint"]
        or canonical(run["precision"]) != canonical(data["precision"])
        or canonical(run["calibration"]["spec"]) != canonical(data["spec"])
        or run["table_sha256"] != data["table_sha256"]
        or run.get("router_sha256") != data.get("router_sha256")
    ):
        raise ValueError("Inconsistent run metadata")
    stats = validate(CalibrationStats(**{**run["calibration"], "spec": spec}))
    expected = plan_precision(spec, stats.counts, QuantizationConfig(**run["config"])).as_dict()
    if canonical(data["precision"]) != canonical(expected):
        raise ValueError("Inconsistent precision plan")
    decisions = expected["decisions"]
    if len(decisions) != spec.layers * spec.experts:
        raise ValueError("Wrong number of precision decisions")
    for key, record in zip(spec.keys(), data["experts"], strict=True):
        path = root / f"layers/{key.layer}/{key.expert}/receipt.json"
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Receipt outside output")
        receipt = read(path)
        if canonical(receipt["expert"]) != canonical(record) or receipt["fingerprint"] != data["fingerprint"]:
            raise ValueError(f"Receipt mismatch at {key}")
        _verify(root, spec, key, record, decisions[f"{key.layer}:{key.expert}"])
    return data


def _inputs(adapter, key, count):
    spec = adapter.spec
    w = tuple(np.asarray(a, dtype="f") for a in adapter.weights(key))
    for role, value in zip(spec.roles, w, strict=True):
        if value.shape != spec.shape(role) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {role} weights at {key}")
    x = np.asarray(adapter.activations(key), dtype="f")
    if x.shape != (count, spec.width) or not np.isfinite(x).all():
        raise ValueError(f"Invalid routed inputs at {key}")
    grams = adapter.moments(x, w)
    if len(grams) != len(w):
        raise ValueError(f"Missing projection moments at {key}")
    return w, grams


def _payloads(batch, counts, codecs, encoder):
    """Fuse adjacent H64 projections only when the adapter shares the same Gram."""
    if len(batch) == 1:
        weights, grams = batch[0]
        return [[encoder.encode(w, g, counts[0], c) for w, g, c in zip(weights, grams, codecs, strict=True)]]
    payloads = [[] for _ in batch]
    i = 0
    while i < len(codecs):
        if codecs[i] != "h64":
            for k, (w, g) in enumerate(batch):
                payloads[k].append(encoder.encode(w[i], g[i], counts[k], codecs[i]))
            i += 1
            continue
        j = i + 1
        while j < len(codecs) and codecs[j] == "h64" and all(g[i] is g[j] for _, g in batch):
            j += 1
        weights = np.stack([np.concatenate(w[i:j]) if j > i + 1 else w[i] for w, _ in batch])
        grams = np.stack([g[i] for _, g in batch])
        blocks = encoder.encode_h64_batch(weights, grams, counts)
        for out, raw, (w, _) in zip(payloads, blocks, batch, strict=True):
            raw = raw.tobytes()
            offset = 0
            for matrix in w[i:j]:
                end = offset + matrix_bytes(*matrix.shape, "h64")
                out.append(raw[offset:end])
                offset = end
            if len(raw) != offset:
                raise ValueError("Invalid HIP batch output size")
        i = j
    return payloads


def _save(spec, key, codecs, payloads, output):
    matrices = {}
    for role, codec, payload in zip(spec.roles, codecs, payloads, strict=True):
        if len(payload) != matrix_bytes(*spec.shape(role), codec):
            raise ValueError(f"Unexpected encoded size for {role}")
        _check_scales(payload, codec, _path(key, role))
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


def quantize(adapter, stats, config, encoder, output: Path, *, encoder_identity: str, batch_size=1,
             publishable=False, encoder_files=None):
    """Quantize or resume. The caller binds the identity of the actual encoder and table."""
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError("Expected batch size in 1..32")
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
        usage="publishable" if publishable else "experimental",
        table_sha256=table_hash,
        router_sha256=router,
        format="pumita-moe-v1",
        encoder=encoder_identity,
        numpy_version=np.__version__,
        calibration=asdict(stats),
        config=asdict(config),
        precision=precision,
    )
    if publishable:
        if getattr(adapter, "provenance", None) != stats.provenance:
            raise ValueError("Adapter provenance disagrees with calibration")
        run["block_format"] = BLOCK_FORMAT
        run["encoder_provenance"] = encoder_receipt(encoder_files, encoder_identity)
        validate_run(run)
    if batch_size > 1:
        run["batch_size"] = batch_size
    signature = fingerprint(run)
    marker = output / "run.json"
    if marker.exists():
        previous = read(marker)
        if not publishable and "usage" not in previous:
            # Preserve the signature used by pre-provenance receipts on resume.
            legacy = dict(run)
            legacy.pop("usage")
            legacy["calibration"] = dict(legacy["calibration"])
            legacy["calibration"].pop("usage")
            legacy["calibration"].pop("provenance")
            if fingerprint(previous) == fingerprint(legacy):
                signature = fingerprint(previous)
        if fingerprint(previous) != signature:
            raise ValueError("Cannot resume a different job")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Expected an empty directory at {output}")
        atomic(marker, canonical(run))
    completed, pending = {}, {}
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
            completed[key] = QuantizedExpert(**item["expert"])
        else:
            pending.setdefault((key.layer, codecs), []).append(key)
    for (layer, codecs), keys in pending.items():
        for start in range(0, len(keys), batch_size):
            group = keys[start : start + batch_size]
            counts = [stats.counts[layer][key.expert] for key in group]
            batch = [_inputs(adapter, key, n) for key, n in zip(group, counts, strict=True)]
            payloads = _payloads(batch, counts, codecs, encoder)
            del batch
            for key, parts in zip(group, payloads, strict=True):
                expert = _save(spec, key, codecs, parts, output)
                receipt = output / f"layers/{key.layer}/{key.expert}/receipt.json"
                atomic(receipt, canonical(dict(fingerprint=signature, expert=asdict(expert))))
                completed[key] = expert
    experts = [completed[key] for key in spec.keys()]
    if adapter.identity != stats.identity:
        raise ValueError("Model or captures changed during encoding")
    if publishable:
        if getattr(adapter, "provenance", None) != stats.provenance:
            raise ValueError("Source provenance changed during encoding")
        if encoder_receipt(encoder_files, encoder_identity) != run["encoder_provenance"]:
            raise ValueError("Encoder artifacts changed during encoding")
    manifest = ExportManifest(spec, signature, precision, experts, table_hash, router,
                              usage=run["usage"])
    document = asdict(manifest)
    if router is None:
        del document["router_sha256"]
    atomic(output / "manifest.json", canonical(document))
    return manifest
