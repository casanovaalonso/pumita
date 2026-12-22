"""Capture per-expert calibration moments from frozen FP32 Ember forwards."""
from contextlib import ExitStack
from pathlib import Path
import json
import sys
from time import perf_counter

import numpy as np
from ember_eval import checkpoint, data, load_model, shard, torch, WINDOWS, WEIGHTS, REV, file_hash
from evaluation.ember_ldlq import collect


@torch.inference_mode()
def capture(root):
    root.mkdir(exist_ok=False)
    torch.set_num_threads(6)
    model = load_model(checkpoint(), {**shard(1), **shard(2)})
    del model.lm_head
    model.cuda()
    fit, _ = data()
    rng = np.random.default_rng(20261222)
    # Draw one window from each consecutive group of eight in the shuffled pool.
    selected = 8 * np.arange(2048) + rng.integers(8, size=2048)
    fit = fit[selected].cuda()
    counts = torch.zeros((23, 32), dtype=torch.long, device="cuda")
    first = torch.zeros((23, 32, 1024, 1024), device="cuda")
    last = torch.zeros((23, 32, 512, 512), device="cuda")
    # Keep one in eight routed inputs to score actual nonlinear expert errors.
    cache = [np.lib.format.open_memmap(root / f"x{i}.npy", "w+", dtype="f", shape=(32768, 1024))
             for i in range(23)]
    routes = [[] for _ in range(23)]
    start = perf_counter()

    def hook(i):
        def observe(module, args):
            x = args[0].reshape(-1, 1024)
            _, ids, gates = module.route(x)
            collect(x, ids, module.w_gate, module.w_up, counts[i], first[i], last[i])
            take = slice(step % 8, None, 8)
            cache[i][step*256:(step+1)*256] = x[take].cpu().numpy()
            routes[i].append((ids[take].cpu(), gates[take].cpu()))
        return observe

    with ExitStack() as stack:
        for i, block in enumerate(model.blocks[1:]):
            stack.enter_context(block.ffn.register_forward_pre_hook(hook(i)))
        for step, batch in enumerate(fit.split(16)):
            model.hidden(batch)
            if step == 0 or (step + 1) % 8 == 0:
                print(step + 1, "/ 128", round(perf_counter()-start, 2), flush=True)
    counts = counts.cpu().numpy()
    if counts.min() < 1 or not np.all(counts.sum(1) == 4 * fit.numel()):
        raise ValueError("Check expert coverage")
    for i, rows in enumerate(routes):
        cache[i].flush()
        ids, gates = (torch.cat(t).numpy() for t in zip(*rows, strict=True))
        if ids.shape != (32768, 4) or not np.allclose(gates.sum(1), 1., atol=1e-5):
            raise ValueError("Invalid sampled routes")
        np.savez(root / f"stats{i}.npz", ids=ids, gates=gates,
                 first=first[i].cpu().numpy(), last=last[i].cpu().numpy())
    report = dict(weights=WEIGHTS, source=REV, fit=WINDOWS[0], counts=counts.tolist(),
                  seconds=perf_counter()-start, gpu=torch.cuda.get_device_name(),
                  peak_bytes=torch.cuda.max_memory_allocated(), tokens=fit.numel(),
                  files={f.name: file_hash(f) for f in root.glob("*.np*")})
    (root / "fit.json").write_text(json.dumps(report), encoding="utf-8")
    print("Capture complete", counts.min(), counts.max(), report["seconds"])


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
