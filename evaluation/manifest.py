"""Canonical JSON fingerprints. Keep trusted digests outside the writable cache."""
import hashlib
import json
import re
from pathlib import Path


def _encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(obj):
    return hashlib.sha256(_encode(obj)).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_once(path, obj):
    data = _encode(obj)
    with Path(path).open("xb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def cache_valid(path, inputs, lock):
    try:
        return (bool(inputs) and digest(inputs) == lock.get("inputs_sha256")
                and file_digest(path) == lock.get("content_sha256"))
    except OSError:
        return False


def record_run(directory, *, inputs, parents, compilers, models, gpu, driver,
               recipes, commands, seeds):
    """Callers supply versioned metadata and content hashes, never mutable pointers."""
    fields = dict(inputs=inputs, parents=parents, compilers=compilers, models=models,
                  gpu=gpu, driver=driver, recipes=recipes, commands=commands, seeds=seeds)
    def text(value):
        return isinstance(value, str) and bool(value.strip())

    for assets in (inputs, parents, models, recipes):
        if not isinstance(assets, dict) or not assets or not all(
                text(name) and text(value) and re.fullmatch("[0-9a-f]{64}", value)
                for name, value in assets.items()):
            raise ValueError("expected named SHA-256 digests")
    if (not isinstance(compilers, dict) or not compilers
            or not all(text(name) and text(version) for name, version in compilers.items())
            or not text(gpu) or not text(driver)
            or not isinstance(commands, list) or not commands or not all(map(text, commands))
            or not isinstance(seeds, list) or not seeds or not all(type(seed) is int for seed in seeds)):
        raise ValueError("incomplete runtime provenance")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    return write_once(directory / "runtime.json", fields)
