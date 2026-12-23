"""Distill joint expert gains into existing Ember RCO scale bytes."""
import gc
import json
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter
from types import MethodType

import numpy as np
from ember_eval import ROOT, torch, shard, file_hash, BatchMemory
from ember_packed import NAMES, read_model, routed_key
from ember_rco import accelerated
from ember_rco_teacher import verify_sample
from evaluation.ember_joint import joint_bmm, fold_rows, same_teacher

BASE = ROOT / "Ember-2B-LDLQ-rco.safetensors"
CACHE = ROOT / "rco01"
REFERENCE = Path("results/trellis-amd/ember-rco-dev.json")
BATCH = 18
STEPS = 480
LR = .003


def compensated(self, xs, e_sorted, counts, C=None, pos=None):
    weights = (self.w_gate, self.w_up, self.w_down)
    return joint_bmm(xs, e_sorted, pos, C, weights, self.row_gains)


def verify_unit(self, xs, e_sorted, counts, C=None, pos=None):
    args = (xs, e_sorted, counts, C, pos)
    expected = type(self)._bmm(self, *args)
    actual = compensated(self, *args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return actual


def export(base, dest, gains, expected_hash):
    """Reuse the pinned safetensors header verbatim, storing provenance separately."""
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix(".partial")
    with base.open("rb") as src, tmp.open("xb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    if file_hash(tmp) != expected_hash:
        raise ValueError("Source changed during fitting")
    with tmp.open("r+b") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        promoted = set(json.loads(header["__metadata__"]["promoted"]))
        for i in range(23):
            for e in range(32):
                for name, gain in zip(NAMES, np.split(gains[i,e],[512,1024]), strict=True):
                    key = f"{routed_key(i,name)}.{e}"
                    lo, hi = header[key]["data_offsets"]
                    f.seek(8+size+lo)
                    raw = np.frombuffer(bytearray(f.read(hi-lo)), "u1").reshape(len(gain),-1)
                    fold_rows(raw, gain, high=(i*32+e in promoted))
                    f.seek(8+size+lo)
                    f.write(raw)
    tmp.rename(dest)


def train(out, mode="joint"):
    if mode not in ("joint", "down"):
        raise ValueError("Expected joint or down")
    torch.set_num_threads(4)
    reference = json.loads(REFERENCE.read_bytes())
    meta = json.loads((CACHE/"teacher.json").read_bytes())
    ids = verify_sample(meta)
    hidden = CACHE / "hidden.npy"
    if (file_hash(BASE) != reference["rco_sha256"] or not same_teacher(meta, reference["search"]["teacher"])
            or file_hash(hidden) != meta["hidden"] or ids.shape != (BATCH*STEPS,32)):
        raise ValueError("Unexpected baseline or calibration")
    targets = np.load(hidden, mmap_mode="c")
    out.mkdir(exist_ok=False)
    head = shard(5)["lm_head.weight"].cuda()
    model = read_model(BASE)
    memory = model.engram
    model.engram = None
    model.cuda()
    from moe_llm.layers import kda
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("The base model must stay frozen")
    gains = torch.ones(23,32,2048, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([gains],lr=LR,eps=1e-10)
    gc.collect()
    torch.cuda.empty_cache()

    def inputs(batch):
        x = batch.cuda()
        model.engram = BatchMemory(x, {k:t.cuda() for k,t in memory(batch).items()})
        return x

    with torch.no_grad():
        x = inputs(ids[:BATCH])
        original = model(x)
        repeat = (model(x)-original).norm().item()/original.norm().item()
        for i, block in enumerate(model.blocks[1:]):
            block.ffn._bmm = MethodType(verify_unit,block.ffn)
            block.ffn.row_gains = gains[i]
        unit = (model(x)-original).norm().item()/original.norm().item()
        print("Relative logit errors, repeat and unit",repeat,unit,flush=True)
        if not (repeat < 1e-4 and unit < 1e-4):
            raise ValueError("Check routing reproducibility")
        for block in model.blocks[1:]:
            block.ffn._bmm = MethodType(compensated,block.ffn)
        kda.kda_reference = accelerated
        error = ((model(x)-original).norm()/original.norm()).item()
        if not error < .001:
            raise ValueError("Attention parity failed")
        print("Expert outputs exact, KDA relative error",error,flush=True)
        del original
    torch.cuda.empty_cache()
    trace = []
    tick = perf_counter()
    for i in range(STEPS):
        opt.zero_grad(set_to_none=True)
        for j, block in enumerate(model.blocks[1:]):
            block.ffn.row_gains = gains[j]
        sl = slice(i*BATCH,(i+1)*BATCH)
        x = inputs(ids[sl])
        ref = torch.nn.functional.linear(torch.from_numpy(targets[sl]).cuda(),head).log_softmax(-1)
        lp = model(x).log_softmax(-1)
        loss = (ref.exp()*(ref-lp)).sum()/x.numel()
        loss.backward()
        if mode == "down":
            gains.grad[:,:,:1024] = 0
        norms = [g.norm().item() for g in gains.grad.split((512,512,1024),dim=2)]
        if (not math.isfinite(loss.item()) or not all(map(math.isfinite,norms))
                or min(norms if mode == "joint" else norms[-1:]) <= 0):
            raise ValueError("Invalid training loss or gradients")
        lr = LR * (.55 + .45*math.cos(math.pi*i/(STEPS-1)))
        opt.param_groups[0]["lr"] = lr
        opt.step()
        with torch.no_grad():
            gains.clamp_(.8,1.2)
        trace.append([loss.item(),*norms])
        del lp,ref,loss
        if i in (0,4) or (i+1)%40 == 0:
            print(i+1,round(perf_counter()-tick,2),np.mean(trace[-40:],0),
                  torch.cuda.max_memory_allocated(),flush=True)
    values = gains.detach().cpu().numpy()
    seconds = perf_counter()-tick
    dest = out / f"Ember-2B-RCO-{mode}.safetensors"
    np.save(out/"gains.npy",values)
    export(BASE,dest,values,reference["rco_sha256"])
    stats = dict(mode=mode, batch=BATCH, steps=STEPS, learning_rate=LR,
                 teacher=meta, baseline=reference["rco_sha256"], output=file_hash(dest),
                 gains=file_hash(out/"gains.npy"), bounds=[float(values.min()),float(values.max())],
                 kda_relative_error=error, repeat_relative=repeat, unit_relative=unit,
                 gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                 peak_bytes=torch.cuda.max_memory_allocated(), seconds=seconds, trace=trace)
    (out/"fit.json").write_text(json.dumps(stats,allow_nan=False)+"\n",encoding="utf-8")
    print(dest,stats["output"],flush=True)


if __name__ == "__main__":
    train(Path(sys.argv[1]),*sys.argv[2:])
