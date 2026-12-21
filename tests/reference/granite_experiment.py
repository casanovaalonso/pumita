"""Granite paired selection experiment. Phase fit freezes choices before dev scoring."""
import argparse
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from granite_probe import (ROOT, SHARDS, GraniteMoeForCausalLM, Config, bind, encode_down,
                           file_digest, init_device, invoke, levels, write_once)
from trellis import transform
from qwen3_ldlq import viterbi
from evaluation.granite_pairs import match, sweep
from evaluation.granite_statistics import summarize

ROWS = np.arange(32, 1024, 64)
GROUPS = np.arange(16) % 8
INDEX = ROWS*8 + GROUPS
BASE = "0e6f325a68373668eea9cc837979f59a51ba89ce10b58cbc9528478a84d4f861"
GPU = "AMD Radeon RX 9070 XT"


def checksum(x):
    return sha256(x.tobytes()).hexdigest()


def bank(w):
    device = init_device(GPU)
    try:
        base = np.stack([encode_down(device, expert) for expert in w])
        if checksum(base) != BASE:
            raise ValueError("Beam reference changed")
        initial = base[:, INDEX]
        x = transform(w[:, ROWS].reshape(-1, 512)).reshape(32, 16, 8, 64)
        x = x[:, np.arange(16), GROUPS]
        scale = initial[:, :, :2].copy().view("<f2").astype("f8")
        noise = np.random.default_rng(731).choice([-1., 1.], size=x.shape)
        targets = np.stack([x, x+.2*scale*noise, x-.2*scale*noise], axis=2)
        candidates = viterbi(device, targets.reshape(-1, 64), np.ones(64),
                             np.repeat(scale.ravel(), 3)).reshape(32, 16, 3, 18)
        codes = np.concatenate((initial[:, :, None], candidates), axis=2)
        if not (codes[:, :, :, :2] == codes[:, :, :1, :2]).all():
            raise ValueError("Scale changed")
        return base, codes
    finally:
        device.close()


def reconstruct(packed, path):
    dll, table = bind(path), levels()
    cfg = Config(c.sizeof(Config), 1, table.ctypes.data, table.size, 8 << 20)
    ctx = c.c_void_p()
    if dll.qa_create(c.byref(cfg), c.byref(ctx)):
        raise RuntimeError("qa_create")
    try:
        out = np.empty((len(packed), packed.shape[1]//8, 512), dtype="f4")
        for src, dst in zip(packed, out, strict=True):
            invoke(dll, ctx, 4, len(dst), 512, src, dst)
        return out
    finally:
        dll.qa_destroy(ctx)


def variants(base, codes, dll):
    # Reconstruct full rows. Each alternative changes only its own H64 group.
    result = []
    for k in range(4):
        subset = base.reshape(32, 1024, 8, 18)[:, ROWS].copy()
        subset[:, np.arange(16), GROUPS] = codes[:, :, k]
        result.append(reconstruct(subset.reshape(32, -1, 18), dll))
    return np.stack(result, axis=2)


def capture(moe, x, shuffled):
    """Run the same expert inputs with a permutation of router inputs in the negative control."""
    state = {}
    def before_router(module, args):
        if shuffled:
            perm = np.random.default_rng(732).permutation(len(args[0]))
            return (args[0][torch.as_tensor(perm, device=x.device)],)

    def save_route(module, args, out):
        state["idx"], state["gates"] = out[1].cpu().numpy(), out[2].double().cpu().numpy()
        state["experts"] = out[-1].topk(8, dim=-1).indices.flatten()[out[0]].cpu().numpy()

    def save_hidden(module, args):
        state["hidden"] = args[0].float().cpu().numpy()
        state["counts"] = args[1]

    hooks = [moe.router.register_forward_pre_hook(before_router),
             moe.router.register_forward_hook(save_route),
             moe.output_linear.register_forward_pre_hook(save_hidden)]
    try:
        moe(x)
    finally:
        for hook in hooks:
            hook.remove()
    return state


def errors(moe, x, diff, shuffled=False):
    data = capture(moe, x, shuffled)
    tokens = x.shape[0]*x.shape[1]
    result = np.zeros((32, 16, 4, tokens))
    active = np.zeros((tokens, 32), bool)
    start = 0
    for i, count in enumerate(data["counts"]):
        sl = slice(start, start+count)
        idx = data["idx"][sl]
        if not (data["experts"][sl] == i).all() or len(set(idx)) != count:
            raise ValueError("Expert alignment")
        active[idx, i] = True
        projected = diff[i].reshape(64, 512) @ data["hidden"][sl].astype("f8").T
        result[i][:, :, idx] = (projected*data["gates"][sl]).reshape(16, 4, count)
        start += count
    if not (active.sum(axis=1) == 8).all():
        raise ValueError("Invalid routes")
    return result, active


def inputs(model, ids):
    # Capture actual pre-MoE activations, in identical batches to the evaluation.
    batches = []
    def hook(module, args):
        batches.append(args[0].detach())

    handle = model.model.layers[0].block_sparse_moe.register_forward_pre_hook(hook)
    try:
        for part in ids.split(8):
            model.model(part, use_cache=False)
    finally:
        handle.remove()
    return torch.cat(batches)


def energy(err, choice):
    r = err[np.arange(32)[:, None], np.arange(16), choice]
    return float((r.sum(axis=0)**2).sum())


def select(model, ids, diff):
    moe = model.model.layers[0].block_sparse_moe
    x = inputs(model, ids)
    err, active = errors(moe, x, diff)
    pairs = match(active)
    random = np.random.default_rng(733).permutation(32).reshape(16, 2).tolist()
    choices = {"base": np.zeros((32, 16), dtype=int)}
    timing = {}
    for arm, pairing in (("independent", pairs), ("joint", pairs), ("random", random), ("shuffled", pairs)):
        source = errors(moe, x, diff, True)[0] if arm == "shuffled" else err
        start = perf_counter()
        choices[arm] = sweep(source, pairing, arm != "independent")
        timing[arm] = perf_counter()-start
    return choices, dict(pairs=pairs, random_pairs=random, selection_seconds=timing,
                         fit_counts=active.sum(axis=0).tolist(),
                         coactivations=[int((active[:, i] & active[:, j]).sum()) for i,j in pairs],
                         fit_energy={k:energy(err,v) for k,v in choices.items()})

def product(base, codes, choices):
    packed = base.copy()
    packed[:, INDEX] = codes[np.arange(32)[:, None], np.arange(16), choices]
    return packed


def evaluate(model, ids, weights):
    moe = model.model.layers[0].block_sparse_moe
    original = moe.output_linear.weight
    refs = []
    def predict(batch):
        return model(batch, use_cache=False).logits

    for batch in ids.split(8):
        ref = predict(batch)
        if not torch.equal(ref, predict(batch)):
            raise ValueError("Non-deterministic BF16 teacher")
        refs.append(ref.cpu())
    results, elapsed = {}, {}
    try:
        for name, weight in weights.items():
            start = perf_counter()
            moe.output_linear.weight = torch.nn.Parameter(weight, requires_grad=False)
            values = []
            for batch, teacher in zip(ids.split(8), refs, strict=True):
                trial = predict(batch)
                for a, b in zip(teacher, trial.cpu(), strict=True):
                    lp, lq = a.double().log_softmax(-1), b.double().log_softmax(-1)
                    values.append(float((lp.exp()*(lp-lq)).sum()/len(a)))
            results[name] = values
            elapsed[name] = perf_counter()-start
    finally:
        moe.output_linear.weight = original
    return dict(kl=results, statistics=summarize(results), evaluation_seconds=elapsed)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.get_device_name(0) != GPU:
        raise ValueError("Wrong accelerator")
    if tuple(map(file_digest, sorted(args.model.glob("*.safetensors")))) != SHARDS:
        raise ValueError("Wrong checkpoint")
    manifest = json.loads((ROOT/"docs/validacion-amd/granite-datos.json").read_bytes())
    def read(split):
        with np.load(args.data, allow_pickle=False) as data:
            arr = data[split]
        if (arr.shape != (64,128) or arr.dtype != np.int64
                or checksum(arr) != manifest["arrays_sha256"][split]):
            raise ValueError("Unpinned tokens")
        return torch.from_numpy(arr).to("cuda")

    start = perf_counter()
    model = GraniteMoeForCausalLM.from_pretrained(args.model, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="eager").eval()
    w = model.model.layers[0].block_sparse_moe.output_linear.weight.float().numpy()
    base, codes = bank(w)
    diff = variants(base, codes, args.dll).astype("f8") - w[:, ROWS, None]
    bank_seconds = perf_counter()-start
    model.to("cuda")
    start = perf_counter()
    choices, report = select(model, read("fit"), diff)
    products = {k:product(base, codes, v) for k,v in choices.items()}
    report.update(bank_sha256=checksum(codes), payload_bytes=base.nbytes,
        bank_and_load_seconds=bank_seconds, fit_seconds=perf_counter()-start,
        payloads={k:checksum(p) for k,p in products.items()},
        changed_blocks={k:int(np.any(p!=base, axis=2).sum()) for k,p in products.items()},
        joint_vs_independent=int(np.any(products["joint"]!=products["independent"], axis=2).sum()),
        choices={k:v.tolist() for k,v in choices.items()}, data=manifest["arrays_sha256"],
        gpu=GPU, torch=torch.__version__, script_sha256=file_digest(Path(__file__)))
    pin = write_once(args.out/"fit.json", report)
    print("fit", pin, report["joint_vs_independent"], report["fit_energy"], flush=True)
    dev = read("dev")
    err, active = errors(model.model.layers[0].block_sparse_moe, inputs(model, dev), diff)
    local = {k:energy(err,v) for k,v in choices.items()}
    weights = {k:torch.from_numpy(reconstruct(p, args.dll)).to("cuda", dtype=torch.bfloat16)
               for k,p in products.items()}
    evaluation = evaluate(model, dev, weights)
    evaluation.update(fit_sha256=pin, dev_energy=local, dev_counts=active.sum(axis=0).tolist())
    print("dev", write_once(args.out/"dev.json", evaluation), local, evaluation["statistics"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "dll", "data", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    run(args)
