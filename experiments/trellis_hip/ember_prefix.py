"""Reproduce the first Ember routed moments without running later blocks."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from ember_eval import ROOT, WEIGHTS, WINDOWS, REV, checkpoint, data, load_model, shard, torch
from evaluation.ember_ldlq import collect


class ReachedExperts(Exception):
    pass


@torch.inference_mode()
def capture(path):
    meta = json.loads((ROOT / "ldlq01/fit.json").read_bytes())
    if (meta["weights"], meta["fit"], meta["source"], meta["tokens"]) != (WEIGHTS, WINDOWS[0], REV, 262144):
        raise ValueError("Wrong Ember calibration reference")
    torch.set_num_threads(6)
    model = load_model(checkpoint(), {**shard(1), **shard(2)})
    del model.lm_head
    model.blocks = model.blocks[:2]
    model.cuda()
    fit, _ = data()
    rng = np.random.default_rng(20261222)
    fit = fit[8*np.arange(2048) + rng.integers(8, size=2048)].cuda()
    counts = torch.zeros(32, dtype=torch.long, device="cuda")
    first = torch.zeros((32, 1024, 1024), device="cuda")
    last = torch.zeros((32, 512, 512), device="cuda")
    routes = []

    def observe(module, args):
        x = args[0].reshape(-1, 1024)
        _, ids, gates = module.route(x)
        collect(x, ids, module.w_gate, module.w_up, counts, first, last)
        take = slice(len(routes) % 8, None, 8)
        routes.append((ids[take].cpu(), gates[take].cpu()))
        raise ReachedExperts

    moe = model.blocks[1].ffn
    with moe.register_forward_pre_hook(observe):
        for batch in fit.split(16):
            try:
                model.hidden(batch)
            except ReachedExperts:
                continue
            raise RuntimeError("Missed first routed layer")
    counts = counts.cpu().numpy()
    np.testing.assert_array_equal(counts, meta["counts"][0])
    ids, gates = (torch.cat(t).numpy() for t in zip(*routes, strict=True))
    with BytesIO() as raw:
        np.savez(raw, ids=ids, gates=gates, first=first.cpu().numpy(), last=last.cpu().numpy())
        stats_hash = sha256(raw.getbuffer()).hexdigest()
    print("Historical stats0.npz match", stats_hash == meta["files"]["stats0.npz"], stats_hash)
    with path.open("xb") as stream:
        np.savez(stream, counts=counts, first=first.cpu().numpy(), last=last.cpu().numpy(),
                 **{k: getattr(moe, "w_"+k).cpu().numpy() for k in ("gate", "up", "down")},
                 revision=WEIGHTS, fit=WINDOWS[0], stats_hash=stats_hash)
    print("Matched all 32 counts", counts.min(), counts.max(), counts.sum())


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
