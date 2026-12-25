"""Prepare text windows and collect actual teacher routes for Mistral 5 Nano.

The preparation CLI requires mistral-common and tiktoken only in its own
environment. The capture bridge runs next to a teacher provided by the caller.
"""

import argparse
import hashlib
import json
import struct
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

TEKKEN_SHA256 = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
FORMAT = "pumita-nano-windows-v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(source, tokenizer_file, out, *, width=256):
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    if sha(tokenizer_file.read_bytes()) != TEKKEN_SHA256:
        raise ValueError("Unexpected Mistral 5 Nano tokenizer")
    tokenizer = Tekkenizer.from_file(tokenizer_file)
    raw = source.read_bytes()
    if tokenizer.n_words != 262144 or not 1 <= width <= 1048576:
        raise ValueError("Invalid vocabulary or window size")
    tokens = bytearray()
    for i, line in enumerate(raw.splitlines()):
        text = line.decode("utf-8")
        ids = tokenizer.encode(text, bos=False, eos=False)
        if not ids or tokenizer.decode(ids) != text or not all(1000 <= t < 262144 for t in ids):
            raise ValueError(f"Empty or invalid tokenizer round trip in row {i}")
        window = ids[:width]
        tokens.extend(struct.pack("<I", len(window)))
        tokens.extend(np.asarray(window, dtype="<u4").tobytes())
    manifest = dict(
        format=FORMAT,
        corpus_sha256=sha(tokens),
        source_sha256=sha(raw),
        tokenizer_sha256=TEKKEN_SHA256,
        max_length=width,
        reset_per_row=True,
        mistral_common=version("mistral-common"),
        tiktoken=version("tiktoken"),
    )
    windows = unpack(tokens, manifest)
    manifest.update(windows=len(windows), tokens=sum(map(len, windows)))
    out.mkdir(parents=True, exist_ok=False)
    (out / "windows.bin").write_bytes(tokens)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def unpack(raw, manifest):
    if (
        manifest["format"] != FORMAT
        or manifest["tokenizer_sha256"] != TEKKEN_SHA256
        or manifest["reset_per_row"] is not True
        or not raw
        or len(raw) % 4
        or sha(raw) != manifest["corpus_sha256"]
    ):
        raise ValueError("Invalid or changed Mistral calibration corpus")
    words = np.frombuffer(raw, dtype="<u4")
    windows = []
    pos = 0
    while pos < len(words):
        n = int(words[pos])
        seq = words[pos + 1 : pos + 1 + n]
        if (
            not 1 <= n <= manifest["max_length"]
            or len(seq) != n
            or np.any(seq < 1000)
            or np.any(seq >= 262144)
        ):
            raise ValueError("Invalid Mistral text window")
        windows.append(seq)
        pos += 1 + n
    return windows


def read_corpus(path):
    manifest = json.loads((path / "manifest.json").read_bytes())
    windows = unpack((path / "windows.bin").read_bytes(), manifest)
    if (len(windows), sum(map(len, windows))) != (manifest["windows"], manifest["tokens"]):
        raise ValueError("Window or token count mismatch")
    return manifest, windows


class Capture:
    """Bind each physical layer's actual latent inputs and selected IDs to the same token stream.

    Accept one or more complete unpadded windows per call. Streams can be
    interleaved by layer. No teacher code, tokenizer, or GPU is imported here.
    """

    def __init__(self, adapter, corpus, out, *, implementation, revision, dtype):
        from pumita.adapters.mistral5_nano import _teacher

        self.spec = adapter.spec
        self.layers = adapter.physical_layer_ids
        self.manifest, self.windows = read_corpus(corpus)
        self.source = adapter.source_identity
        self.out = out
        self.teacher = dict(
            implementation=implementation,
            revision=revision,
            dtype=dtype,
            corpus_sha256=self.manifest["corpus_sha256"],
        )
        _teacher(self.teacher)
        self.next_window = [0] * len(self.layers)
        self.out.mkdir(parents=True, exist_ok=False)

    def record(self, physical_layer, first_window, token_ids, latent, selected):
        from pumita.adapters.mistral5_nano import _validate_arrays

        layer = self.layers.index(physical_layer)
        if first_window != self.next_window[layer]:
            raise ValueError("Out-of-order teacher window")
        latent, selected = _validate_arrays(latent, selected, self.spec)
        ids = np.asarray(token_ids)
        if ids.shape != (len(latent),) or ids.dtype.kind not in "iu":
            raise ValueError("Expected unpadded input token IDs in teacher row order")
        stop, used = first_window, 0
        while used < len(ids):
            if stop >= len(self.windows):
                raise ValueError("Unexpected extra teacher tokens")
            seq = self.windows[stop]
            if not np.array_equal(ids[used : used + len(seq)], seq):
                raise ValueError("Teacher tokens differ from the prepared windows")
            used += len(seq)
            stop += 1
        for suffix, array, dtype in (("x", latent, "<f4"), ("ids", selected, "<u2")):
            with (self.out / f"capture-{layer:02}.{suffix}").open("ab") as stream:
                np.asarray(array, dtype=dtype).tofile(stream)
        self.next_window[layer] = stop

    def finish(self):
        from pumita.adapters.mistral5_nano import write_capture

        if any(n != len(self.windows) for n in self.next_window):
            raise ValueError("Not all routed layers saw all windows")
        dataset = self.out / "dataset"
        if dataset.exists():
            raise FileExistsError(dataset)
        staging = Path(tempfile.mkdtemp(dir=self.out, prefix="assembling-"))
        written = []
        count = self.manifest["tokens"]
        for layer in range(len(self.layers)):
            files = [self.out / f"capture-{layer:02}.{suffix}" for suffix in ("x", "ids")]
            x = np.fromfile(files[0], dtype="<f4").reshape(count, self.spec.width)
            ids = np.fromfile(files[1], dtype="<u2").reshape(count, self.spec.top_k)
            write_capture(staging, layer, x, ids, source_identity=self.source, teacher=self.teacher)
            del x, ids
            written.extend(files)
        staging.rename(dataset)
        for file in written:
            file.unlink()
        return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True, help="One UTF-8 document per line")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Official tekken.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=256)
    args = parser.parse_args()
    print(json.dumps(prepare(args.text, args.tokenizer, args.out, width=args.width), indent=2))
