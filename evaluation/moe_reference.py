"""Bind a split BF16 reference to a previously audited GGUF conversion."""
import argparse
import hashlib
import json
from pathlib import Path

from quantize import gguf, TYPE


def signatures(path, first=True):
    r = gguf.GGUFReader(path)
    tensors = {}
    for t in r.tensors:
        shape = list(map(int, t.shape))
        while len(shape) > 1 and shape[-1] == 1:
            shape.pop()
        tensors[t.name] = (tuple(shape), t.tensor_type)
    fields = {}
    if first:
        for name, field in r.fields.items():
            if name.startswith("tokenizer.chat_template"):
                continue
            if name.startswith(("tokenizer.", "qwen4exp.")) or name == "general.architecture":
                h = hashlib.sha256()
                for part in field.parts:
                    h.update(part)
                fields[name] = h.hexdigest()
    split = tuple(int(r.fields[k].contents()) if k in r.fields else None
                  for k in ("split.no", "split.count"))
    return fields, tensors, split


def bind(source, shards, audit):
    first = shards[0][0]
    fields, tensors, _ = signatures(source)
    if not fields or "tokenizer.ggml.tokens" not in fields:
        raise ValueError("Missing tokenizer")
    known = set()
    for i, (path, sha) in enumerate(shards):
        other, current, split = signatures(path, first=(i == 0))
        if split != (i, len(shards)) or known.intersection(current):
            raise ValueError("Incorrect shard order or duplicate tensor")
        if i == 0 and other != fields:
            raise ValueError("Tokenizer or architecture mismatch")
        for name, (shape, kind) in current.items():
            if name not in tensors or shape != tensors[name][0] or kind not in (TYPE.BF16, TYPE.F32):
                raise ValueError(f"Unexpected reference tensor {name}")
        known.update(current)
    if known != set(tensors):
        raise ValueError("Incomplete reference")
    if (source.stat().st_size, source.stat().st_mtime_ns) != (audit["teacher_bytes"], audit["teacher_mtime"]):
        raise ValueError("Control differs from audited source")
    vocab = hashlib.sha256()
    for name in sorted(fields):
        if name.startswith("tokenizer."):
            vocab.update(bytes.fromhex(fields[name]))
    out = dict(vocab_size=audit["vocab_size"], sha256=dict(
        teacher=shards[0][1], control=audit["sha256"]["teacher"],
        candidate=audit["sha256"]["candidate"], vocab=vocab.hexdigest()),
        other_shards={p.name: sha for p, sha in shards[1:]},
        teacher_bytes=first.stat().st_size, teacher_mtime=first.stat().st_mtime_ns,
        control_bytes=audit["teacher_bytes"], control_mtime=audit["teacher_mtime"],
        candidate_bytes=audit["candidate_bytes"], candidate_mtime=audit["candidate_mtime"])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "audit", "directory", "manifest", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    shards = [(args.directory / Path(row["rfilename"]).name, row["lfs"]["sha256"])
              for row in manifest["files"]]
    result = bind(args.source, shards, json.loads(args.audit.read_bytes()))
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
