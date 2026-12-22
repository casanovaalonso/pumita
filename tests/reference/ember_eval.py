"""Ember Engram calibration and full-model development on Windows ROCm."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

os.environ["MOE_SDPA"] = "flash"  # upstream name for default PyTorch order
os.environ["TORCH_COMPILE_DISABLE"] = "1"
import numpy as np
import torch
from safetensors.torch import load_file

from evaluation.ember_tables import encode_table, decode_table, hottest
from scripts.granite_split import file_hash

ROOT = Path("build/ember-2b")
SOURCE = ROOT / "source"
REV = "0a490ae4a41762ec437693d39aed460c231e6a61"
WEIGHTS = "469b555a1583042b7cc22fb81b91322b81fc9843"
WINDOWS = ["99b8db0ed588761a800c3cd903873cdddbb365df82b0f7c8aab9939f92daf130",
           "8407e3e8b52d55e918134a03ada2423277abe6345de2d88cd957ac193e16cb8c"]
ARMS = ("fp32", "row2", "random", "frequency", "row4")


def checkpoint():
    files = {"config.json": "b3077ed99e1eeede1821c990f777d17b1410e86322d1a4554fd39534ebe83b39",
             "model.safetensors.index.json": "9fba41964a207ca60d7da808edb02632294580ba38cf4d77e4f2ae89af587af5"}
    for name, digest in files.items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(name)
    git = ["git", "-C", str(SOURCE)]
    if (subprocess.check_output(git + ["rev-parse", "HEAD"]).decode().strip() != REV
            or subprocess.check_output(git + ["status", "--porcelain"])):
        raise ValueError("Expected a clean pinned Ember checkout")
    sys.path[:0] = [str(SOURCE.resolve()), str((SOURCE / "runs/mac_eval").resolve())]
    import mac_lm
    from moe_llm.layers import common, engram
    # Use Ember's shifted implementation for KDA and dilated Engram convolutions.
    # This avoids vendor-specific depthwise kernels and external MIOpen caches.
    common.conv_silu = engram.conv_silu = common._conv_silu_shifted
    cfg = json.loads((ROOT / "config.json").read_bytes())
    values = {k: v for k, v in cfg.items() if k in mac_lm.ModelConfig.__dataclass_fields__}
    config = mac_lm.ModelConfig.from_dict(values).replace(**dict(mac_lm.CPU_OVERRIDES, moe_impl="bmm"))
    with torch.device("meta"):
        model = mac_lm.MoELLM(config)
    return model.eval().requires_grad_(False)


def shard(i):
    hashes = ["60844d7189f630528a59440b6626a799741a613b47e79ffc13836670daa6179e",
              "914b70285dcf49f2dda09e486e37ffd4139bc4c2cb877fb586460cc8a960bc87",
              "acb737f87a1c943986c917cfa0aa0bba6c7ba3857ad3510c876f931273d9ff18",
              "e1b5893a0b96a58ee9307eb058fba0f2546002547a37285cb78025a1691f92d7",
              "a1d8db00762c2a7c4e48195e5cbaa08dd683e88dba47fa5cdeac9d80edcbd03e"]
    path = ROOT / f"model-{i:05d}-of-00005.safetensors"
    if file_hash(path) != hashes[i-1]:
        raise ValueError(path)
    index = json.loads((ROOT / "model.safetensors.index.json").read_bytes())["weight_map"]
    tensors = load_file(str(path))
    if set(tensors) != {k for k, name in index.items() if name == path.name}:
        raise ValueError("Unexpected tensor inventory")
    return tensors


def data():
    with np.load(ROOT / "windows.npz") as windows:
        arrays = [windows[k] for k in ("fit", "dev")]
    if (any(a.dtype != np.dtype("<i8") for a in arrays)
            or [a.shape for a in arrays] != [(16384, 128), (512, 128)]
            or [sha256(a.tobytes()).hexdigest() for a in arrays] != WINDOWS):
        raise ValueError("Unexpected partition")
    return [torch.from_numpy(a) for a in arrays]


def calibrate(memory, fit):
    counts = [np.zeros(n, dtype="i8") for n in memory.rows]
    for batch in fit.split(256):
        for acc, idx in zip(counts, memory.indices(batch), strict=True):
            np.add.at(acc, idx.numpy().ravel(), 1)
    if any(c.sum() != fit.numel() * 16 for c in counts):
        raise ValueError("Missing Engram lookups")
    return counts


def selection(n, counts, arm, layer):
    if arm == "frequency":
        return hottest(counts, n // 4)
    if arm == "random":
        mask = np.zeros(n, bool)
        mask[np.random.default_rng(20261222 + layer).choice(n, n // 4, replace=False)] = True
        return mask
    if arm not in ("row2", "row4"):
        raise ValueError(arm)
    return np.full(n, arm == "row4", bool)


def roundtrip(rows, counts, arm, layer, observed=None):
    mask = selection(len(rows), counts, arm, layer)
    packed = encode_table(rows, mask)
    decoded = decode_table(packed, *rows.shape)
    return decoded, dict(bytes=len(packed), sha256=sha256(packed).hexdigest(),
                         dev_hits=None if observed is None else int(mask[observed].sum()),
                         upgraded=int(mask.sum()), fit_hits=int(counts[mask].sum()))


@torch.inference_mode()
def check():
    model = checkpoint()
    model.load_state_dict(shard(1), strict=False, assign=True)
    fit, dev = data()
    memory = model.engram
    counts = calibrate(memory, fit)
    ids = dev[:8]
    cpu = memory.indices(ids)
    gpu = memory.indices(ids.cuda(), tuple(x.cuda() for x in
                         (memory.canon, memory.mult, memory.mods, memory.offs)))
    for a, b in zip(cpu, gpu, strict=True):
        torch.testing.assert_close(a, b.cpu(), rtol=0, atol=0)
    print("Verified indices", sum(x.numel() for x in cpu), torch.cuda.get_device_name())
    print("Distinct fit rows", [int(np.count_nonzero(c)) for c in counts])
    rows = memory.tables[0].numpy()
    for arm in ARMS[1:]:
        decoded, report = roundtrip(rows, counts[0], arm, 0)
        ref = rows[cpu[0].numpy()]
        mse = np.mean((ref - decoded[cpu[0].numpy()])**2)
        print(arm, report, "smoke mse", mse, flush=True)


class BatchMemory(torch.nn.Module):
    """Reuse exact ID-only lookups across model passes without storing four models."""

    def __init__(self, ids, values):
        super().__init__()
        self.ids = ids
        self.values = values

    def forward(self, ids):
        if ids is not self.ids:
            raise ValueError("Mismatched batch")
        return self.values


def prepare(memory, fit, dev):
    counts = calibrate(memory, fit)
    bank = {arm: {} for arm in ARMS}
    reports = []
    for i, (layer, idx) in enumerate(zip(memory.layers, memory.indices(dev), strict=True)):
        rows = memory.tables[i].numpy()
        observed = idx.numpy()
        bank["fp32"][layer] = torch.from_numpy(rows[observed]).flatten(-2)
        report = dict(layer=layer, shape=list(rows.shape), original_bytes=rows.nbytes,
                      distinct_fit_rows=int(np.count_nonzero(counts[i])),
                      total_fit_hits=int(counts[i].sum()), total_dev_hits=idx.numel())
        for arm in ARMS[1:]:
            decoded, stats = roundtrip(rows, counts[i], arm, i, observed)
            bank[arm][layer] = torch.from_numpy(decoded[observed]).flatten(-2)
            del decoded
            report[arm] = stats
        if report["frequency"]["bytes"] != report["random"]["bytes"]:
            raise ValueError("Mismatched budget")
        reports.append(report)
        print("Prepared layer", layer, report["frequency"], flush=True)
    return bank, reports


def load_model(model, state):
    for i in range(3, 6):
        part = shard(i)
        if state.keys() & part.keys():
            raise ValueError("Duplicate weights")
        state.update(part)
    return restore(model, state)


def restore(model, state):
    """Load all persistent weights and initialize Ember's training-only counters."""
    model.load_state_dict(state, strict=True, assign=True)
    for module in model.modules():
        # The non-persistent routing counters are only read during training.
        if "load" in module._non_persistent_buffers_set:
            module.load = torch.zeros_like(module.load, device="cpu")
    if any(t.is_meta for t in model.buffers()):
        raise ValueError("Uninitialized buffer")
    return model


def evaluate(model, bank, dev, batch_size):
    from evaluation.ember_tables import window_metrics
    original = model.engram
    metrics = {arm: [] for arm in ARMS}
    try:
        for start in range(0, len(dev), batch_size):
            sl = slice(start, start + batch_size)
            ids = dev[sl].cuda()
            model.engram = original
            reference = original(ids)
            for layer in original.layers:
                torch.testing.assert_close(reference[layer].cpu(), bank["fp32"][layer][sl], rtol=0, atol=0)
            teacher = model(ids)
            metrics["fp32"].append(window_metrics(ids, teacher, teacher))
            for arm in ARMS[1:]:
                model.engram = BatchMemory(ids, {k: v[sl].cuda() for k, v in bank[arm].items()})
                trial = model(ids)
                metrics[arm].append(window_metrics(ids, teacher, trial))
                del trial
            del teacher
            if start == 0 or (start + batch_size) % 64 == 0:
                print("Scored", min(start + batch_size, len(dev)), flush=True)
    finally:
        model.engram = original
    return {arm: np.vstack(chunks) for arm, chunks in metrics.items()}


@torch.inference_mode()
def run(dest, batch, wait_seconds=0):
    if dest.exists():
        raise FileExistsError(dest)
    if batch <= 0:
        raise ValueError("Invalid batch")
    fit, dev = data()
    model = checkpoint()
    state = {**shard(1), **shard(2)}
    model.engram.load_state_dict({k.removeprefix("engram."): v for k, v in state.items()
                                  if k.startswith("engram.")}, strict=True, assign=True)
    start = perf_counter()
    bank, reports = prepare(model.engram, fit, dev)
    prepared = perf_counter()
    print("Table round trips complete", prepared-start, flush=True)
    if wait_seconds:
        from time import sleep
        while not (ROOT / "model-00003-of-00005.safetensors").exists():
            if perf_counter() - prepared > wait_seconds:
                raise TimeoutError("Missing third shard")
            sleep(2)
    model = load_model(model, state)
    del state
    print("Loaded", len(model.state_dict()), "tensors", flush=True)
    # Check the FP32 forward against the CPU on a separate short calibration prefix.
    probe = fit[:1, :16]
    cpu = model(probe)
    model.cuda()
    gpu = model(probe.cuda()).cpu()
    delta = (cpu - gpu).norm() / cpu.norm()
    print("Relative CPU-GPU logit difference", delta.item(), flush=True)
    if not torch.isfinite(delta) or delta > 0.01:
        raise ValueError("Inspect CPU/GPU parity")
    tick = perf_counter()
    scores = evaluate(model, bank, dev, batch)
    summary = {k: dict(ppl=float(np.exp(v[:, 0].mean())), kl=float(v[:, 1].mean()))
               for k, v in scores.items()}
    result = dict(model="Liquor-06/Ember-2B-base", revision=WEIGHTS, source=REV,
                  fit_tokens=fit.numel(), dev_targets=dev.numel()-len(dev), windows_sha256=WINDOWS,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, numpy=np.__version__,
                  batch=batch, tables=reports, cpu_gpu_relative_l2=delta.item(),
                  preparation_seconds=prepared-start, evaluation_seconds=perf_counter()-tick,
                  metrics=summary, window_nll_kl={k: v.tolist() for k, v in scores.items()})
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, allow_nan=False)
        f.write("\n")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--wait-seconds", type=int, default=0,
                        help="Wait for the third shard after preparing the two Engram shards")
    args = parser.parse_args()
    torch.set_num_threads(6)
    if args.check:
        check()
    elif args.out:
        run(args.out, args.batch, args.wait_seconds)
    else:
        parser.error("Choose --check or --out")
