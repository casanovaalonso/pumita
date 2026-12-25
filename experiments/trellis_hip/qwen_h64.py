"""Qwen4 H64 bank operations shared by the BF16 encoder and layer studies.

Importing this module does not load a GPU library or inspect local model files.
"""
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from hip_encoder import HipEncoder
from qwen_bf16_shards import MID, WIDTH

BATCH = 16
SIZE = WIDTH * MID // 64 * 18
LEVELS = Path(__file__).resolve().parents[2] / "formats/trellis-h64-v1/levels.f32le"
TABLE_SHA256 = "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"


def load_levels(path=LEVELS):
    """Read the exact little-endian codebook used by Caldera's circular reader."""
    data = path.read_bytes()
    if len(data) != 4096 * 4 or sha256(data).hexdigest() != TABLE_SHA256:
        raise ValueError(f"Unexpected H64 level table in {path}")
    return np.frombuffer(data, dtype="<f4")


def hidden(x, gate, up):
    v = x @ gate.T
    return (v / (1 + np.exp(-np.clip(v, -80, 80)))) * (x @ up.T)


def moment(x):
    return x.T @ x if len(x) else np.eye(x.shape[1], dtype="f")


def check_repeat(a, b):
    if not np.array_equal(a, b):
        raise ValueError(f"{np.count_nonzero(a != b)} mismatched bytes")


def encode(session, w, gram, counts, refit=False, adaptive=False, device_adaptive=False,
           output_h128=False):
    start = clock()
    n = counts.clip(min=1)
    if adaptive:
        normalized = gram.astype("d") / n[:, None, None]
        session.prepare_batch((normalized + normalized.swapaxes(1,2)) * .5, samples=n)
    else:
        session.prepare_moments(gram, n, adaptive=device_adaptive)
    t = clock()
    packed = session.encode_batch(w, refit=refit, output_h128=output_h128)
    done = clock()
    return packed.reshape(BATCH, -1, SIZE), np.array([t-start, done-t])


def open_encoders(stack, directory, flag, *, circular=False):
    """Open gate/up and down together, checking the search mode for each."""
    table = load_levels()
    dll = directory / "trellis_tiled.dll"
    pair = []
    for width, rows in ((WIDTH, 2 * MID), (MID, WIDTH)):
        session = stack.enter_context(HipEncoder(
            dll, width, rows, table, batch_size=BATCH, circular=circular))
        if (session.search_mode != (2 if circular else 1) or
                getattr(session.lib, "trellis_ablation", lambda: 0)() != flag):
            raise ValueError(f"Wrong HIP mode in {directory}")
        pair.append(session)
    with dll.open("rb") as stream:
        return pair, file_digest(stream, "sha256").hexdigest()
