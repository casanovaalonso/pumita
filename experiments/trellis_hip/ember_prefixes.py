"""Replay the three first routed Ember inputs, stopping before block 3's FFN."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from ember_eval import ROOT, WEIGHTS, WINDOWS, REV, checkpoint, data, load_model, shard, torch
from evaluation.ember_ldlq import collect


BLOCKS = (1, 2, 3)


class ReachedLastRouter(Exception):
    """Stop the prefix before executing the final routed FFN."""


def verify(block, tensors, routes, meta, deterministic=False):
    counts = tensors["counts"].cpu().numpy()
    np.testing.assert_array_equal(counts, meta["counts"][block-1])
    ids, gates = (torch.cat(t).cpu().numpy() for t in zip(*routes, strict=True))
    first, last = (tensors[k].cpu().numpy() for k in ("first", "last"))
    with BytesIO() as raw:
        np.savez(raw, ids=ids, gates=gates, first=first, last=last)
        digest = sha256(raw.getbuffer()).hexdigest()
    historical = meta["files"][f"stats{block-1}.npz"]
    if digest != historical and (block == 1 or not deterministic):
        raise ValueError(f"Block {block} routing or moments differ from historical stats: {digest}")
    return dict(counts=counts, first=first, last=last, stats_hash=digest, revision=WEIGHTS,
                fit=WINDOWS[0], historical=historical, block=block)


@torch.inference_mode()
def capture(callback=None, *, save_dir=None, deterministic=False):
    previous = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        if deterministic:
            torch.use_deterministic_algorithms(True)
        return _capture(callback, save_dir, deterministic)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn)


def _capture(callback, save_dir, deterministic):
    """Pass each block's borrowed tensors to callback(block, tensors), then verify.

    All six tensors (counts, first, last, gate, up, down) are on the current GPU.
    Weights have Ember's [expert, input, output] order. Read on the current
    PyTorch stream or synchronize explicitly. Treat callback outputs as provisional
    until capture returns the verified hashes. No capture files are written unless
    save_dir is provided.
    """
    meta = json.loads((ROOT / "ldlq01/fit.json").read_bytes())
    if (meta["weights"], meta["fit"], meta["source"], meta["tokens"]) != (WEIGHTS, WINDOWS[0], REV, 262144):
        raise ValueError("Wrong Ember calibration reference")
    torch.set_num_threads(6)
    model = load_model(checkpoint(), {**shard(1), **shard(2)})
    del model.lm_head
    model.blocks = model.blocks[:BLOCKS[-1]+1]
    model.cuda()
    fit, _ = data()
    rng = np.random.default_rng(20261222)
    fit = fit[8*np.arange(2048) + rng.integers(8, size=2048)].cuda()
    tensors, routes = {}, {}

    def hook(block):
        out = tensors[block]

        def observe(module, args):
            x = args[0].reshape(-1, 1024)
            _, ids, gates = module.route(x)
            collect(x, ids, out["gate"], out["up"], out["counts"], out["first"], out["last"])
            take = slice(len(routes[block]) % 8, None, 8)
            routes[block].append((ids[take].clone(), gates[take].clone()))
            if block == BLOCKS[-1]:
                raise ReachedLastRouter
        return observe

    with ExitStack() as stack:
        for block in BLOCKS:
            moe = model.blocks[block].ffn
            tensors[block] = dict(counts=torch.zeros(32, dtype=torch.long, device="cuda"),
                                  first=torch.zeros((32, 1024, 1024), device="cuda", dtype=torch.float32),
                                  last=torch.zeros((32, 512, 512), device="cuda", dtype=torch.float32),
                                  gate=moe.w_gate, up=moe.w_up, down=moe.w_down)
            routes[block] = []
            stack.enter_context(moe.register_forward_pre_hook(hook(block)))
        for step, batch in enumerate(fit.split(16), 1):
            try:
                model.hidden(batch)
            except ReachedLastRouter:
                if step % 32 == 0:
                    print(f"Captured {step}/128 batches", file=sys.stderr, flush=True)
            else:
                raise RuntimeError("Missed block 3 routed input")

    if callback is not None:
        for block in BLOCKS:
            callback(block, tensors[block])

    hashes = {}
    for block in BLOCKS:
        arrays = verify(block, tensors[block], routes[block], meta, deterministic)
        hashes[block] = arrays["stats_hash"]
        if save_dir is not None:
            suffix = "deterministic" if deterministic else "verified"
            dest = Path(save_dir) / f"ember{block}-{suffix}.npz"
            if dest.exists():
                with np.load(dest) as cached:
                    np.testing.assert_equal(cached["stats_hash"].item(), arrays["stats_hash"])
            if not dest.exists():
                weights = {k: tensors[block][k].cpu().numpy() for k in ("gate", "up", "down")}
                with dest.open("xb") as stream:
                    np.savez(stream, **arrays, **weights)
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--save-dir", type=Path, default=Path("build/trellis-hip"))
    args = parser.parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps(capture(save_dir=args.save_dir, deterministic=args.deterministic)))
