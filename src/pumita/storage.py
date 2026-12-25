"""Small, atomic receipts and streaming identities for large artifacts."""

import hashlib
import json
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


def read(path: Path):
    def unique(items):
        data = dict(items)
        if len(data) != len(items):
            raise ValueError(f"Duplicate key in {path}")
        return data

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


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
