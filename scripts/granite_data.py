"""Build Granite windows from the approved V01 fit/dev view only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from evaluation.data import DOMAINS
from evaluation.development import load_view
TEXTS = (
    "The capital of France is Paris. The river that crosses the city is the Seine.",
    "Para sumar dos fracciones con distinto denominador necesitamos calcular un denominador común.",
    "def squared_distance(a, b):\n    return sum((x-y)**2 for x, y in zip(a, b))",
    "Water expands when it freezes. This is why a block of ice floats in a glass of water.",
)
SOURCE_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
GRANITE_SHA = "d3b4df07a0ce3940b15c77e2ea17ab5627ca0c4bf982d2eb37966aea0a81c918"


def hashed(data):
    return sha256(data).hexdigest()


def grams(ids, n=32):
    return {tuple(ids[i:i+n]) for i in range(len(ids)-n+1)}


def build(view, source, target):
    if source.truncation or source.padding or target.truncation or target.padding:
        raise ValueError("Unexpected tokenizer settings")
    excluded = set()
    for text in TEXTS:
        ids = target.encode(text, add_special_tokens=False).ids
        excluded |= grams(ids, min(8, len(ids)))
    seen = set(excluded)
    manifest = {}
    arrays = {}
    for split in ("fit", "dev"):
        selected = {domain: [] for domain in DOMAINS}
        for row in view[split]:
            domain = row["domain"]
            if len(selected[domain]) == 16:
                continue
            text = source.decode(row["tokens"], skip_special_tokens=False)
            if source.encode(text, add_special_tokens=False).ids != row["tokens"]:
                continue
            tokens = target.encode(text, add_special_tokens=False).ids
            if len(tokens) < 128:
                continue
            tokens = tokens[:128]
            if grams(tokens, 8) & excluded:
                continue
            overlap = grams(tokens)
            if seen & overlap:
                continue
            seen |= overlap
            selected[domain].append((tokens, dict(id=row["id"], origin=row["origin"],
                source_tokens_sha256=row["tokens_sha256"],
                granite_tokens_sha256=hashed(np.asarray(tokens, dtype="<i8").tobytes()))))
        if any(len(v) != 16 for v in selected.values()):
            raise ValueError("Insufficient independent windows")
        ordered = [item for domain in DOMAINS for item in selected[domain]]
        arrays[split] = np.asarray([item[0] for item in ordered], dtype="<i8")
        manifest[split] = [dict(item[1], domain=domain) for domain in DOMAINS
                           for item in selected[domain]]
    return arrays, manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--source-tokenizer", type=Path, required=True)
    parser.add_argument("--granite-tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if (hashed(args.source_tokenizer.read_bytes()) != SOURCE_SHA
            or hashed(args.granite_tokenizer.read_bytes()) != GRANITE_SHA):
        raise ValueError("Unexpected tokenizer identity")
    view = load_view(args.view)
    arrays, rows = build(view, Tokenizer.from_file(str(args.source_tokenizer)),
                         Tokenizer.from_file(str(args.granite_tokenizer)))
    manifest = dict(rule="first 16 per domain in V01 order; exact source roundtrip; first 128 Granite tokens; exclude shared 32-grams",
        view_sha256=hashed(args.view.read_bytes()),
        source_tokenizer_sha256=hashed(args.source_tokenizer.read_bytes()),
        granite_tokenizer_sha256=hashed(args.granite_tokenizer.read_bytes()),
        arrays_sha256={k: hashed(v.tobytes()) for k, v in arrays.items()}, rows=rows)
    if args.out.exists() or args.manifest.exists():
        raise FileExistsError("Output already exists")
    with args.out.open("xb") as f:
        np.savez(f, **arrays)
    with args.manifest.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
