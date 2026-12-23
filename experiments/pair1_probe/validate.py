"""Single-matrix PAIR1 checks. No transformer forward or tokenizer."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def projection(path, name):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        record = json.loads(f.read(size))[f"model.layers.0.mlp.{name}_proj.weight"]
        assert record["dtype"] == "BF16"
        a, b = record["data_offsets"]
        f.seek(8 + size + a)
        raw = f.read(b - a)
    values = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    return values.reshape(record["shape"]).T, hashlib.sha256(raw).hexdigest()


def had(x):
    h = np.ones((1, 1))
    for _ in range(7):
        h = np.kron(h, [[1, 1], [1, -1]])
    return (x.reshape(-1, 128) @ (h / np.sqrt(128))).reshape(x.shape)


def encode(inner, table):
    # Test fixture only. Two greedy laps approximate a circular path.
    k, n = inner.shape
    tiles = inner.reshape(k//16, 16, n//16, 16).transpose(0, 2, 1, 3).reshape(-1, 16, 16)
    j = np.arange(128)
    row = 2*((j//4)%4) + 8*(j%2)
    col = j//16 + 8*((j//2)%2)
    target = np.stack((tiles[:, row, col], tiles[:, row+1, col]), axis=-1)
    state = np.zeros(len(tiles), dtype=np.int32)
    words = np.zeros((len(tiles), 16), dtype="<u4")
    for step in range(256):
        pos = step % 128
        options = ((state[:, None] << 4) & 65535) + np.arange(16)
        error = table[options] - target[:, pos, None, :]
        code = (error[..., 0]**2 + error[..., 1]**2).argmin(1).astype(np.int32)
        state = ((state << 4) & 65535) + code
        if step >= 128:
            words[:, pos//8] |= (code.astype("<u4") << (28 - 4*(pos%8)))
    return words


def unpack(words, table, k, n):
    # Independent MSB-first circular bit stream and inverse tile permutation.
    bits = np.unpackbits(words.astype(">u4").view("u1"), axis=1)
    bits = np.concatenate((bits[:, -12:], bits), axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(bits, 16, axis=1)[:, ::4]
    idx = np.packbits(windows, axis=-1).view(">u2").reshape(-1, 128)
    tile = np.empty((len(words), 16, 16))
    for c in range(16):
        for r in range(16):
            pair = (c%8)*16 + (r%8//2)*4 + 2*(c//8) + r//8
            tile[:, r, c] = table[idx[:, pair], r%2]
    return tile.reshape(k//16, n//16, 16, 16).transpose(0, 2, 1, 3).reshape(k, n)


def validate(folder, path, name, aligned):
    w, digest = projection(path, name)
    if aligned:
        w = w[:512, :]
    a, b = w.shape
    w = np.pad(w, ((0, -a % 128), (0, -b % 128)))
    k, n = w.shape
    with (folder / "ref.bin").open("rb") as f:
        f.seek(16384 + 4*(12 + 65536*4))  # PAIR1 n=32
        rate = np.fromfile(f, "<u4", 3)
        table = np.fromfile(f, "<f2", 131072).reshape(-1, 2).astype(float)
    rng = np.random.default_rng(42)
    su = rng.choice([-1, 1], k).astype("<f4")
    sv = (rng.choice([-1, 1], n)*w.astype(float).std()/table.std()).astype("<f4")
    words = encode(had(had(w / sv).T * su).T, table)
    dense = had(had(unpack(words, table, k, n).T).T) * su[:, None] * sv
    inputs = rng.normal(size=(8, k)).astype("<f4")
    inputs[:, a:] = 0
    inputs[:4] = 0
    inputs[1, 0] = inputs[2, a-1] = 1
    inputs[3, :a] = (-1.)**np.arange(a)
    expected = inputs.astype(float) @ dense
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        src, dst = Path(temp)/"in.bin", Path(temp)/"out.bin"
        with src.open("wb") as stream:
            for x in (np.array([k,n,len(inputs)], "<u4"), rate, su, sv, words, inputs):
                x.tofile(stream)
        subprocess.run([folder/"gemv.exe", src, dst], check=True)
        actual = np.fromfile(dst, "<f4").reshape(expected.shape)
    np.testing.assert_array_equal(actual[0], 0)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5, equal_nan=False)
    relative = np.linalg.norm(actual[1:]-expected[1:], axis=1)/np.linalg.norm(expected[1:], axis=1)
    assert np.max(relative) < 2e-6
    return dict(matrix=name, source_sha256=digest, used=[a,b], packed=[k,n],
                vectors=len(inputs), max_abs=float(abs(actual-expected).max()),
                max_relative_l2=float(relative.max()))


if __name__ == "__main__":
    path = Path("data/agent_lab/hf/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots/"
                "12fd25f77366fa6b3b4b768ec3050bf629380bac/model.safetensors")
    cases = [("up", True), ("gate", False), ("up", False), ("down", False)]
    print(json.dumps([validate(Path(sys.argv[1]), path, *case) for case in cases], indent=2))
