"""Stream the pinned Mistral 5 Nano text backbone, one block at a time.

Run as python -m scripts.nano_text.capture with the checkout and src on sys.path.
Calibration and held-out rows never share recurrent state or causal attention.
"""

import argparse
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pumita.adapters.mistral5_nano import Mistral5NanoAdapter, write_capture

from ..mistral_calibration import read_corpus
from .attention import attention
from .gdp import gdp
from .moe import expert_sum, feed_forward, project, route
from .residual import final_read, initialize, read, write


def blocks(pattern):
    """E is stored under the preceding mixer ID. Dense FFNs have their own ID."""
    for i, symbol in enumerate(pattern):
        if symbol in "M*":
            yield i, symbol, pattern[i + 1 : i + 2]


def batches(windows, batch, start=0):
    """Return original token spans. Temporary padding is to the causal right only."""
    pos = start
    for first in range(0, len(windows), batch):
        lengths = [len(seq) for seq in windows[first : first + batch]]
        n = sum(lengths)
        width = max(lengths)
        select = None
        if n != width * len(lengths):
            select = torch.from_numpy(np.flatnonzero(np.arange(width) < np.array(lengths)[:, None])).cuda()
        yield slice(pos, pos + n), len(lengths), width, select
        pos += n


def mix(state, specs, mixer, w):
    for span, batch, width, select in specs:
        x = read(state[span].unsqueeze(0), w, "attention").squeeze(0)
        if select is not None:
            x = x.new_zeros((batch * width, x.shape[-1])).index_copy_(0, select, x)
        y = mixer(x.view(batch, width, -1), w).flatten(0, 1)
        if select is not None:
            y = y.index_select(0, select)
        state[span] = write(state[span].unsqueeze(0), y.unsqueeze(0), w, "attention")[0]


def ffn(state, specs, w, routed=None):
    prefix = "ffn.ffn" if routed is None else "shared_experts"
    for span, *_ in specs:
        s = state[span].unsqueeze(0)
        shared = feed_forward(read(s, w, "ffn"), w, prefix)
        extra = None if routed is None else project(routed[span], w).unsqueeze(0)
        state[span] = write(s, shared, w, "ffn", extra_update=extra)[0]


def dispatch(state, specs, w):
    parts = [route(read(state[span].unsqueeze(0), w, "shortcut_moe")[0], w) for span, *_ in specs]
    return tuple(torch.cat(t) for t in zip(*parts, strict=True))


def quality(state, windows, w):
    # A small next-token check on the first independent documents. Do not mix
    # targets across document boundaries or compute full vocabulary logits at once.
    end = sum(map(len, windows[:4]))
    hidden = final_read(state[:end].unsqueeze(0), w)[0]
    head = w("output.weight")
    records = []
    pos = 0
    for seq in windows[:4]:
        target = torch.tensor(seq[1:].astype("int64"), device="cuda")
        chunks = hidden[pos : pos + len(seq) - 1].split(64)
        scores = []
        for x, y in zip(chunks, target.split(64), strict=True):
            logits = F.linear(x, head).float()
            scores.append(
                torch.stack(
                    [
                        F.cross_entropy(logits, y, reduction="none"),
                        F.cross_entropy(logits, y.roll(1), reduction="none"),
                        (logits.argmax(-1) == y).float(),
                    ]
                )
            )
        if scores:
            records.append(torch.cat(scores, 1))
        pos += len(seq)
    if not records:
        raise ValueError("No next-token targets")
    values = torch.cat(records, 1)
    nll, shifted, accuracy = values.mean(1).tolist()
    return dict(targets=values.shape[1], nll=nll, shifted_nll=shifted, top1=accuracy)


def revision():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_text(encoding="utf-8").encode("utf-8"))
    return h.hexdigest()


@torch.inference_mode()
def run(source, corpus, out, batch, heldout=None):
    if batch < 1 or not torch.version.hip:
        raise ValueError("Expected PyTorch ROCm and a positive batch size")
    code = revision()
    adapter = Mistral5NanoAdapter(source)
    pattern = json.loads((source / "params.json").read_bytes())["hybrid_layer_pattern"]
    if tuple(i for i, _, kind in blocks(pattern) if kind == "E") != tuple(adapter.physical_layer_ids):
        raise ValueError("Layer numbering mismatch")
    print("Checking original shards", flush=True)
    identity = adapter.source_identity
    windows, datasets, specs = [], [], []
    start = 0
    for name, path in (("fit", corpus), ("dev", heldout)):
        if path is None:
            continue
        manifest, seqs = read_corpus(path)
        if max(map(len, seqs)) > 256:
            raise ValueError("Only short text windows supported")
        stop = start + manifest["tokens"]
        teacher = dict(
            implementation="pumita-nano-text-eager",
            revision=code,
            dtype="bf16-mxfp4-fp32-reductions",
            corpus_sha256=manifest["corpus_sha256"],
            torch=str(torch.__version__),
            device=torch.cuda.get_device_name(),
            batch=batch,
        )
        datasets.append((out / name, slice(start, stop), teacher))
        specs.extend(batches(seqs, batch, start))
        windows.extend(seqs)
        start = stop
    if heldout and len({seq.tobytes() for seq in windows}) != len(windows):
        raise ValueError("Repeated corpus window")
    out.mkdir(parents=True, exist_ok=False)

    def observe(ordinal, latent, route_ids, info):
        for dest, span, teacher in datasets:
            receipt = write_capture(
                dest,
                ordinal,
                latent[span].float().cpu().numpy(),
                route_ids[span].cpu().numpy(),
                source_identity=adapter.source_identity,
                teacher=teacher,
            )
            counts = json.loads(receipt.read_bytes())["counts"]
            info[dest.name] = dict(covered=sum(c > 0 for c in counts), min=min(counts), max=max(counts))

    state, global_weights, logs = forward(adapter, windows, specs, observe)
    check = quality(state, windows, global_weights)
    print("Next-token sanity", check, flush=True)
    if not (0 < check["nll"] < check["shifted_nll"] and check["top1"] > 0):
        raise ValueError("Failed next-token sanity check")
    if adapter.source_identity != identity or code != revision():
        raise ValueError("Source or teacher changed during capture")
    result = dict(source=identity, revision=code, blocks=logs, sanity=check)
    (out / "complete.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


@torch.inference_mode()
def forward(adapter, windows, specs, observe, bank=None):
    """Use one text backbone for calibration and paired evaluation.

    bank replaces just the routed matrices. Routing is computed afresh.
    """
    source = adapter.source
    pattern = json.loads((source / "params.json").read_bytes())["hybrid_layer_pattern"]
    spans = [span for span, *_ in specs]
    print("Text windows", len(windows), "tokens", spans[-1].stop, flush=True)
    # Use validated file offsets. Avoid creating a PyTorch storage covering
    # a whole multi-GiB shard on Windows. Maps are read-only, never written.
    maps = {
        f: np.memmap(source / f, mode="r", dtype=np.uint8)
        for f in {d["file"] for d in adapter._tensors.values()}
    }

    def load(key):
        d = adapter._tensors[key]
        kind = {"U8": "u1", "BF16": "<u2", "F32": "<f4"}[d["dtype"]]
        view = np.ndarray(tuple(d["shape"]), dtype=kind, buffer=maps[d["file"]], offset=d["offset"])
        x = torch.from_numpy(view.copy())
        return x.view(torch.bfloat16) if kind == "<u2" else x

    def weights(prefix):
        @lru_cache(maxsize=40)
        def get(suffix):
            return load(prefix + suffix).cuda()

        return get

    ids = torch.from_numpy(np.concatenate(windows).astype("int64"))
    embedding = load("tok_embeddings.weight")
    state = initialize(embedding.index_select(0, ids).cuda().unsqueeze(0))[0].contiguous()
    del embedding
    logs = []
    for i, symbol, kind in blocks(pattern):
        t = time.monotonic()
        prefix = f"layers.{i}."
        w = weights(prefix)
        info = dict(physical=i, mixer=symbol)
        if kind == "E":
            ordinal = adapter.physical_layer_ids.index(i)
            latent, route_ids, factors = dispatch(state, specs, w)
            if not torch.isfinite(factors).all() or not torch.allclose(
                factors.sum(-1), torch.full_like(factors[:, 0], 3.16)
            ):
                raise ValueError("Invalid routing weights")
            observe(ordinal, latent, route_ids, info)
            routed = expert_sum(
                latent,
                route_ids,
                factors,
                lambda k: load(prefix + k),
                spans=spans,
                projection=None if bank is None else bank.layer(ordinal),
            )
            del latent, route_ids, factors
        mix(state, specs, gdp if symbol == "M" else attention, w)
        if kind == "E":
            ffn(state, specs, w, routed)
            del routed
        elif kind == "-":
            ffn(state, specs, weights(f"layers.{i + 1}."))
        w.cache_clear()
        peak = state.abs().amax().item()
        if not 0 < peak < float("inf"):
            raise ValueError(f"Invalid hidden state at {i}")
        info.update(
            peak=peak,
            seconds=round(time.monotonic() - t, 3),
            peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
        )
        print(json.dumps(info), flush=True)
        logs.append(info)
    return state, weights(""), logs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "corpus", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    run(**vars(args))
