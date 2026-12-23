"""Freeze calibration-only FP32 hidden targets for the Ember RCO experiment."""
from pathlib import Path
import sys
import json
from hashlib import sha256
from time import perf_counter

from ember_eval import data, checkpoint, load_model, shard, torch, WEIGHTS, WINDOWS, REV, file_hash
import numpy as np

STEPS, BATCH, WIDTH, SEED = 960, 9, 32, 20261223


def sample():
    fit, _ = data()
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(len(fit))[:STEPS * BATCH]
    offsets = rng.integers(129 - WIDTH, size=len(ids))
    return fit[ids[:, None], offsets[:, None] + np.arange(WIDTH)]


def verify_sample(meta):
    from evaluation.ember_rco import check_teacher
    ids = sample()
    check_teacher(meta, WINDOWS[0], REV, WEIGHTS, sha256(ids.numpy().tobytes()).hexdigest())
    return ids


@torch.no_grad()
def cache(root):
    root.mkdir(exist_ok=False)
    torch.set_num_threads(6)
    model = load_model(checkpoint(), {**shard(1), **shard(2)})
    del model.lm_head
    model.cuda()
    ids = sample()
    start = perf_counter()
    hidden = np.lib.format.open_memmap(root / "hidden.npy", "w+", dtype="f",
                                       shape=(*ids.shape, 1024))
    for j, batch in enumerate(ids.split(64)):
        hidden[64*j:64*(j+1)] = model.hidden(batch.cuda())[0].cpu().numpy()
        if j % 20 == 0:
            print("teacher", j, round(perf_counter()-start, 2), flush=True)
    hidden.flush()
    if not np.isfinite(hidden).all():
        raise ValueError("Nonfinite teacher")
    meta = dict(weights=WEIGHTS, source=REV, pool=WINDOWS[0], seed=SEED,
                ids=sha256(ids.numpy().tobytes()).hexdigest(), tokens=ids.numel(),
                hidden=file_hash(root / "hidden.npy"), seconds=perf_counter()-start)
    (root / "teacher.json").write_text(json.dumps(meta))
    print(meta)


if __name__ == "__main__":
    cache(Path(sys.argv[1]))
