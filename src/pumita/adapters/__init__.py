"""Discover a local adapter by its metadata, without loading model weights."""

from importlib import import_module

# Only bundled readers are allowed. A checkpoint cannot request Python imports.
_READERS = {
    "moe.json": "arrays",
    "config.json": "qwen4",
    "params.json": "mistral5_nano",
}


def reader(source):
    matches = [name for marker, name in _READERS.items() if (source / marker).is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one of {', '.join(_READERS)} in {source}")
    return import_module(f".{matches[0]}", __name__)
