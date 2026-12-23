"""Run live-routing RCO over Ember's frozen Trellis and Q4_0 candidates."""
import gc
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from types import MethodType

import numpy as np
from ember_eval import checkpoint, load_model, shard, torch, file_hash, ROOT
from ember_packed import read_model, verify_plan, NAMES, gguf, Q4
from ember_rco_teacher import verify_sample, BATCH, STEPS, SEED
from evaluation.ember_rco import draw, advance, retract, parallel_kda, scaled_bmm
from torch.utils.checkpoint import checkpoint as rematerialize

BASE = ROOT / "Ember-2B-LDLQ-importance.safetensors"
LIB = ROOT / "ldlq01"
BUDGET = 248


def mixed_bmm(self, xs, e_sorted, counts, C=None, pos=None):
    """Apply the same discrete group decision to gate, up and down."""
    buf = xs.new_zeros(self.E, C, self.d)
    buf.index_put_((e_sorted, pos), xs)

    def branch(gate, up, down):
        h = torch.nn.functional.silu(torch.bmm(buf, gate)) * torch.bmm(buf, up)
        return torch.bmm(h, down)[e_sorted, pos]

    low = branch(self.w_gate, self.w_up, self.w_down)
    gate, up, down = self.alternative
    h = torch.nn.functional.silu(scaled_bmm(buf, *gate)) * scaled_bmm(buf, *up)
    high = scaled_bmm(h, *down)[e_sorted, pos]
    p = self.choice[e_sorted, None]
    return low * (1-p) + high * p


def set_choices(model, mask):
    for block, choices in zip(model.blocks[1:], mask.reshape(23, 32), strict=True):
        block.ffn.choice = choices


def accelerated(q, k, v, g_raw, beta_logits, a_log, dt_bias):
    from moe_llm.layers.kda import kda_gate, l2norm
    return rematerialize(parallel_kda, l2norm(q), l2norm(k), v,
                         kda_gate(g_raw, a_log, dt_bias), beta_logits.sigmoid(),
                         use_reentrant=False, preserve_rng_state=False)


def setup(plan, base, library):
    teacher = load_model(checkpoint(), {**shard(1), **shard(2)})
    student = read_model(base, (library, "uniform", None, plan))
    memory = student.engram
    student.engram = None
    student.cuda()
    for block, ref in zip(student.blocks[1:], teacher.blocks[1:], strict=True):
        moe = block.ffn
        weights = []
        for key in NAMES:
            rows = getattr(ref.ffn, key).transpose(1, 2).contiguous().numpy()
            raw = gguf.quants.quantize(rows, Q4)
            blocks = raw.reshape(*rows.shape[:2], -1, 18)
            scale = blocks[..., :2].copy().view("<f2").astype("f")
            body = blocks[..., 2:]
            codes = np.concatenate((body & 15, body >> 4), axis=-1).astype("i1") - 8
            if not np.array_equal((codes * scale).reshape(rows.shape), gguf.quants.dequantize(raw, Q4)):
                raise ValueError("Q4_0 mismatch")
            weights.append((torch.from_numpy(codes).cuda(), torch.from_numpy(scale).cuda()))
        moe.alternative = weights
        moe._bmm = MethodType(mixed_bmm, moe)
    return student, memory, teacher.lm_head.cuda()


def initial(plan):
    gains = torch.tensor([a-b for a,b in plan["errors"]], dtype=torch.float64)
    rank = gains.argsort(descending=True, stable=True).argsort()
    return retract(3.0 * (.5 - rank.double()/len(gains)), BUDGET)


def run(root, library=LIB, base=BASE):
    torch.set_num_threads(4)
    out = root / "search"
    start = perf_counter()
    meta = json.loads((root / "teacher.json").read_bytes())
    ids = verify_sample(meta)
    if meta["hidden"] != file_hash(root / "hidden.npy"):
        raise ValueError("Invalid teacher cache")
    targets = np.load(root / "hidden.npy", mmap_mode="c")
    plan = json.loads((library / "candidates/plan.json").read_bytes())
    verify_plan(base, library, plan)
    out.mkdir(exist_ok=False)
    model, memory, head = setup(plan, base, library)
    gc.collect()
    torch.cuda.empty_cache()
    print("Loaded", perf_counter()-start, torch.cuda.memory_allocated(), flush=True)
    from moe_llm.layers import kda
    from ember_eval import BatchMemory
    z = initial(plan)
    m, v = torch.zeros_like(z), torch.zeros_like(z)
    gen = torch.Generator().manual_seed(SEED)
    trace = []
    # Validate the accelerated attention against Ember before changing logits.
    with torch.no_grad():
        batch = ids[:BATCH]
        x = batch.cuda()
        model.engram = BatchMemory(x, {k: t.cuda() for k,t in memory(batch).items()})
        base_mask = torch.zeros(len(z))
        base_mask[plan["promoted"]] = 1
        set_choices(model, base_mask.cuda())
        ref = model(x)
        kda.kda_reference = accelerated
        alt = model(x)
        diff = (alt-ref).norm().item()/ref.norm().item()
        print("KDA relative logit error", diff, flush=True)
        if not diff < .02:
            raise ValueError("Inspect attention parity")
        del alt, ref
    torch.cuda.empty_cache()
    tick = perf_counter()
    for i in range(STEPS):
        fraction = i/(STEPS-1)
        lr = .01 + .035*(1 + math.cos(math.pi*fraction))
        temperature = .15**fraction
        u = torch.rand(len(z), generator=gen, dtype=z.dtype).clamp(1e-12, 1-1e-12)
        logits = z.detach().requires_grad_()
        choice = draw(logits, u.logit(), BUDGET, temperature)
        if choice.sum().item() != BUDGET:
            raise ValueError("Discrete budget violation")
        set_choices(model, choice.float().cuda())
        sl = slice(i*BATCH, (i+1)*BATCH)
        x = ids[sl].cuda()
        model.engram = BatchMemory(x, {k:t.cuda() for k,t in memory(ids[sl]).items()})
        ref = head(torch.from_numpy(targets[sl]).cuda()).log_softmax(-1)
        lp = model(x).log_softmax(-1)
        loss = (ref.exp() * (ref - lp)).sum() / x.numel()
        grad, = torch.autograd.grad(loss, logits)
        if not torch.isfinite(grad).all() or grad.norm() == 0 or not torch.isfinite(loss):
            raise ValueError("Degenerate loss or allocation gradient")
        z, m, v = advance(z, grad, m, v, i+1, BUDGET, lr)
        error = abs(z.sigmoid().sum().item()-BUDGET)
        if not error < 1e-9:
            raise ValueError("Continuous budget violation")
        trace.append([loss.item(), grad.norm().item(), error])
        del lp, ref, loss, grad
        if i in (0, 4) or (i+1) % 40 == 0:
            chosen = sorted(z.topk(BUDGET).indices.tolist())
            stats = dict(step=i+1, promoted=chosen, trace=trace, logits=z.tolist(),
                         teacher=meta, peak_bytes=torch.cuda.max_memory_allocated(),
                         kda_relative_error=diff, seconds=perf_counter()-tick,
                         plan=file_hash(library / "candidates/plan.json"))
            print(i+1, round(stats["seconds"],2), np.mean(trace[-40:],0),
                  len(set(chosen)-set(plan["promoted"])), stats["peak_bytes"], flush=True)
            with (out / f"step-{i+1:04d}.json").open("x") as f:
                json.dump(stats, f, allow_nan=False)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
