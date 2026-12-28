"""Small, atomic receipts and streaming identities for large artifacts."""

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def fingerprint(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def _unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("duplicate JSON key")
    return data


def loads(raw):
    """Decode strict JSON, including rejection of finite literals that overflow."""
    def constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    def number(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"Non-finite JSON number: {value}")
        return result

    return json.loads(raw, object_pairs_hook=_unique, parse_constant=constant, parse_float=number)


def read(path: Path):
    return loads(path.read_bytes())


def atomic(path: Path, data: bytes):
    path.parent.mkdir(exist_ok=True, parents=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def require_fields(record, expected):
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")
    for key, value in expected.items():
        if type(record.get(key)) is not type(value) or record[key] != value:
            raise ValueError(f"Missing or mismatched {key}")
