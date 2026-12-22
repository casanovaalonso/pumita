"""Build a local Qwen4 exploratory corpus outside the full V01 selection."""
import argparse
from array import array
from contextlib import contextmanager
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path

from .corpus import CATALOG_SHA256, preflight_candidates
from .data import DOMAINS, TOKENIZER, _Index, _Overlap, _real_tokenizer
from .development import catalog
from .history import build_history
from .manifest import digest, file_digest, write_once
from .selection import select_documents


class Params(c.Structure):
    # llama_model_params from build/amd-src/include/llama.h
    _fields_ = [("devices", c.c_void_p), ("overrides", c.c_void_p),
                ("layers", c.c_int32), ("modes", c.c_int32 * 4),
                ("ptrs", c.c_void_p * 4), ("vocab_only", c.c_bool),
                ("flags", c.c_bool * 5)]


@contextmanager
def tokenizer(dll, gguf):
    lib = c.CDLL(str(dll.resolve()))
    lib.llama_model_default_params.restype = Params
    params = lib.llama_model_default_params()
    params.layers = 0
    params.vocab_only = True
    lib.llama_model_load_from_file.argtypes = [c.c_char_p, Params]
    lib.llama_model_load_from_file.restype = c.c_void_p
    lib.llama_model_free.argtypes = [c.c_void_p]
    lib.llama_model_free.restype = None
    lib.llama_model_get_vocab.argtypes = [c.c_void_p]
    lib.llama_model_get_vocab.restype = c.c_void_p
    lib.llama_tokenize.argtypes = [c.c_void_p, c.c_char_p, c.c_int32, c.c_void_p,
                                   c.c_int32, c.c_bool, c.c_bool]
    model = lib.llama_model_load_from_file(str(gguf).encode(), params)
    if not model:
        raise ValueError("Cannot load Qwen4 vocabulary")
    try:
        vocab = lib.llama_model_get_vocab(model)
        if not vocab:
            raise ValueError("Missing vocabulary")

        def encode(data):
            buf = (c.c_int32 * len(data))()
            n = lib.llama_tokenize(vocab, data, len(data), buf, len(buf), False, False)
            if n <= 0:
                raise ValueError("Tokenization failed")
            return buf[:n]
        yield encode
    finally:
        lib.llama_model_free(model)


def runs(ids):
    packed = array("I", ids).tobytes()
    return {packed[i:i+128] for i in range(0, len(packed)-124, 4)}


def select(stream, index, source, encode, previous, count):
    groups = {d: [] for d in DOMAINS}
    old_ids = {r["id"] for r in previous}
    seen = set().union(*(runs(r["tokens"]) for r in previous))
    for row in stream:
        group = groups[row["domain"]]
        if len(group) == count or row["id"] in old_ids:
            continue
        tokens = source.encode(row["text"], add_special_tokens=False).ids
        if not 256 <= len(tokens) <= 2048:
            continue
        data = row["text"].encode()
        ids = encode(data)
        window = tuple(ids[:256])
        current = runs(window)
        if len(window) < 256 or not seen.isdisjoint(current):
            continue
        try:
            index.add(dict(row, tokens=tokens), TOKENIZER, window=tokens[:256])
        except _Overlap:
            continue
        seen.update(current)
        record = {k: v for k, v in row.items() if k != "text"}
        record.update(sha256=sha256(data).hexdigest(), tokens=list(window), length=len(ids))
        group.append((record, data))
        if all(len(g) == count for g in groups.values()):
            return [item for batch in zip(*groups.values()) for item in batch]
    raise ValueError(f"Insufficient documents: {[len(g) for g in groups.values()]}")


def build(args):
    lock = catalog()
    history = build_history()
    source = _real_tokenizer(history)
    stream = preflight_candidates(args.corpus)
    # Derive only an exclusion index. Do not construct or export private splits.
    protected, summary = select_documents(stream, history["history"], lock["seed"], source)
    if digest(dict(summary, documents_sha256=digest(protected))) != lock["selection_sha256"]:
        raise ValueError("V01 exclusion boundary changed")
    index = _Index()
    for row in history["history"] + protected:
        index.add(row, TOKENIZER, historical=True)
    previous = json.loads(args.previous.read_bytes())["records"]
    with tokenizer(args.dll, args.gguf) as encode:
        rows = select(stream, index, source, encode, previous, 512)
    docs = args.out / "docs"
    docs.mkdir(parents=True)
    h = sha256()
    for i, (_, data) in enumerate(rows):
        (docs / f"{i:04d}.txt").write_bytes(data)
        h.update(data + b"\n")
    manifest = dict(records=[r for r, _ in rows], sha256=h.hexdigest(),
                    catalog_sha256=CATALOG_SHA256, selection_sha256=lock["selection_sha256"],
                    skipped=summary["scanned"], history_sha256=lock["history_index_sha256"],
                    previous_sha256=file_digest(args.previous), tokenizer=args.gguf.name,
                    dll_sha256=file_digest(args.dll))
    print(len(rows), h.hexdigest(), write_once(args.out / "originals.json", manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--dll", type=Path, default=Path("build/amd-fork-serve/bin/llama.dll"))
    parser.add_argument("--corpus", type=Path, default=Path("build/v01-custody-21"))
    parser.add_argument("--previous", type=Path, default=Path("build/moe35-data/originals.json"))
    parser.add_argument("--out", type=Path, default=Path("build/expanded-data/strict"))
    build(parser.parse_args())
