"""Audit GGUF identity, tokenizer, FFN coverage and unchanged tensors before scoring."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from quantize import gguf, select, TYPE


def fields(reader, vocab_only):
    h = hashlib.sha256()
    for key, field in sorted(reader.fields.items()):
        if key.startswith("GGUF.") or key in ("general.file_type", "trellis.encoder"):
            continue
        if vocab_only and not key.startswith("tokenizer."):
            continue
        for part in field.parts:
            h.update(part)
    return h.hexdigest()


def inspect(path, targets=None):
    reader = gguf.GGUFReader(path)
    if targets is None:
        original = True
        targets = select(reader)
    else:
        original = False
    tensors = {}
    unchanged = hashlib.sha256()
    converted = set()
    for t in reader.tensors:
        shape = tuple(map(int, t.shape))
        if t.name in targets:
            converted.add(t.name)
            if not original:
                if t.tensor_type != TYPE.TRELLIS2 or tuple(t.data.shape) != targets[t.name]:
                    raise ValueError(f"Bad output type or shape for {t.name}")
                blocks = t.data.reshape(-1, 18)
                for i in range(0, len(blocks), 1 << 20):
                    scales = blocks[i:i+(1 << 20), :2].copy().view("<u2")
                    if np.any((scales == 0) | (scales >= 0x7c00)):
                        raise ValueError(f"Invalid scale in {t.name}")
            tensors[t.name] = (shape, "target")
        else:
            unchanged.update(t.name.encode())
            unchanged.update(t.data)
            tensors[t.name] = (shape, t.tensor_type.name)
    if set(targets) != converted or len(tensors) != len(reader.tensors):
        raise ValueError("Missing or repeated tensor")
    info = dict(metadata=fields(reader, False), vocab=fields(reader, True),
                vocab_size=len(reader.fields["tokenizer.ggml.tokens"].data),
                unchanged=unchanged.hexdigest(), tensors=tensors)
    return targets, info


def audit(teacher, candidate):
    paths = dict(teacher=teacher, candidate=candidate)
    stat = {key: p.stat() for key, p in paths.items()}
    targets, source = inspect(teacher)
    _, output = inspect(candidate, targets)
    if source != output:
        raise ValueError(f"Changed fields: {[k for k in source if source[k] != output[k]]}")
    hashes = dict(vocab=source["vocab"], unchanged=source["unchanged"], metadata=source["metadata"])
    result = dict(sha256=hashes, vocab_size=source["vocab_size"], converted=len(targets),
                  unchanged=len(source["tensors"])-len(targets),
                  blocks=sorted({int(name.split(".")[1]) for name in targets}))
    for key, path in paths.items():
        with path.open("rb") as stream:
            hashes[key] = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_mtime_ns != stat[key].st_mtime_ns:
            raise ValueError(f"{path} changed during audit")
        result[key + "_mtime"] = stat[key].st_mtime_ns
        result[key + "_bytes"] = stat[key].st_size
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "candidate", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = audit(args.teacher, args.candidate)
    print(json.dumps(result), flush=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
