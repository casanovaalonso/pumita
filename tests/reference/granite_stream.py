"""Resume Granite layer-0 calibration and full-model development by source shard."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from granite_experiment import (GPU, SHARDS, ROWS, GraniteMoeForCausalLM, bank, checksum,
                                file_digest, match, product, reconstruct, variants)
from evaluation.granite_stream import windows, gram_sweep, energy
from evaluation.granite_stream_eval import score
from evaluation.manifest import digest
from scripts.granite_split import COUNTS, partition


def load(model_path, dll):
    if torch.cuda.get_device_name(0) != GPU:
        raise ValueError("Unexpected device")
    if tuple(map(file_digest, sorted(model_path.glob("*.safetensors")))) != SHARDS:
        raise ValueError("Checkpoint changed")
    model = GraniteMoeForCausalLM.from_pretrained(model_path, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="eager").eval()
    w = model.model.layers[0].block_sparse_moe.output_linear.weight.float().numpy()
    base, codes = bank(w)
    delta = variants(base, codes, dll).astype("f8") - w[:, ROWS, None]
    return model.to("cuda"), base, codes, delta


def prefix(model, tokens):
    """Stop after attention, residual and post-attention normalization at layer 0."""
    core = model.model
    layer = core.layers[0]
    h = core.embed_tokens(tokens) * core.embedding_multiplier
    pos = torch.arange(tokens.shape[1],device=tokens.device)
    mask = core._update_causal_mask(None, h, pos, None, False)
    rotary = core.rotary_emb(h, pos[None])
    attn = layer.self_attn(hidden_states=layer.input_layernorm(h), attention_mask=mask,
                           position_ids=pos[None], past_key_values=None, use_cache=False,
                           cache_position=pos, position_embeddings=rotary)[0]
    return layer.post_attention_layernorm(h + attn * layer.residual_multiplier)


def accumulate(moe, x, diff, perm=None):
    """FP32 products per batch with FP64 addition across batches."""
    n = len(x)
    _, idx, gates, counts, _ = moe.router(x if perm is None else x[perm])
    a, b = moe.input_linear(x[idx], counts).chunk(2,dim=-1)
    hidden = (moe.activation(a)*b).float()
    # Grouped rows pair each active slot with its own expert and token.
    cols = torch.cat([h @ d for h,d in zip(hidden.split(counts),diff,strict=True)])
    cols.mul_(gates.float()[:,None])
    expert = torch.from_numpy(np.repeat(np.arange(32), counts)).to(x.device)
    loc = expert*n+idx
    sparse = torch.zeros((32*n,64),device=x.device)
    sparse.index_copy_(0,loc,cols)
    z = sparse.view(32,n,16,4).permute(2,0,3,1).reshape(16,128,n)
    gram = z @ z.transpose(1,2)
    membership = torch.zeros(32*n,device=x.device)
    membership.index_fill_(0,loc,1.)
    membership = membership.view(32,n)
    return gram, membership @ membership.T


def stats(model, diff, batches, seed):
    moe = model.model.layers[0].block_sparse_moe
    gram = torch.zeros((2,16,128,128), dtype=torch.float64, device="cuda")
    counts = torch.zeros((32,32),dtype=torch.float64,device="cuda")
    total = 0
    rng = np.random.default_rng(seed)
    for ids, valid, _ in batches:
        h = prefix(model,torch.from_numpy(ids).to("cuda"))
        rows = np.flatnonzero(valid)
        x = h.flatten(0,1).index_select(0,torch.from_numpy(rows).to("cuda"))
        regular, active = accumulate(moe, x, diff)
        perm = torch.from_numpy(rng.permutation(len(rows))).to("cuda")
        shuffled, _ = accumulate(moe, x, diff, perm)
        gram[0] += regular
        gram[1] += shuffled
        counts += active
        total += len(rows)
    gram, counts = gram.cpu().numpy(), counts.cpu().numpy()
    if not np.isfinite(gram).all() or counts.trace()!=8*total or counts.sum()!=64*total:
        raise ValueError("Invalid accumulated statistics")
    return gram, counts.astype(np.int64), total


def choose_all(grams, counts):
    pairs = match_from_counts(counts)
    random = np.random.default_rng(733).permutation(32).reshape(16,2).tolist()
    choices = {"base":np.zeros((32,16),dtype=np.int64)}
    for name in ("independent","joint","random","shuffled"):
        choices[name], _ = gram_sweep(grams[int(name=="shuffled")],
            random if name=="random" else pairs, name!="independent")
    return choices, pairs, {k:energy(grams[0],v) for k,v in choices.items()}


def match_from_counts(counts):
    pairs, used = [], set()
    for i,j in sorted(zip(*np.triu_indices(32,1)), key=lambda p:(-int(counts[p]),p)):
        if i not in used and j not in used:
            pairs.append((int(i),int(j)))
            used.update((i,j))
    return pairs


def check(args):
    model, base, codes, delta = load(args.model, args.dll)
    diff = torch.from_numpy(delta.reshape(32,64,512).transpose(0,2,1).copy()).float().cuda()
    from granite_experiment import inputs, errors
    with np.load(args.check, allow_pickle=False) as data:
        ids = data["fit"][:8]
    t = torch.from_numpy(ids).cuda()
    ref = inputs(model,t)
    torch.testing.assert_close(prefix(model,t), ref, rtol=0, atol=0)
    err, active = errors(model.model.layers[0].block_sparse_moe, ref, delta)
    z = err.transpose(1,0,2,3).reshape(16,128,-1)
    expected = z @ z.transpose(0,2,1)
    gram, count, n = stats(model,diff,[(ids,np.ones_like(ids,bool),None)],732)
    np.testing.assert_array_equal(active.astype("i8").T @ active.astype("i8"), count)
    assert match_from_counts(count)==match(active)
    np.testing.assert_allclose(gram[0],expected,atol=2e-5,rtol=2e-5)
    print("control", n, "max_abs",np.max(abs(gram[0]-expected)),flush=True)
    from evaluation.granite_pairs import sweep
    for joint in (False,True):
        choice,_ = gram_sweep(gram[0],match(active),joint)
        np.testing.assert_array_equal(choice,sweep(err,match(active),joint))
    with np.load(args.root/"math-0000.npz",allow_pickle=False) as data:
        ids,lens = data["ids"],data["lengths"]
    from itertools import islice
    for size in (32,128):
        start = perf_counter()
        _,_,n = stats(model,diff,islice(windows(ids,lens,lens>0,size),8),732)
        print(size,n,n/(perf_counter()-start),torch.cuda.max_memory_reserved(),flush=True)

def release(path, data):
    if path.exists():
        if digest(json.loads(path.read_bytes())) != digest(data):
            raise ValueError(f"Different experiment: {path}")
        return
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",",":")),encoding="utf-8")
    tmp.replace(path)


def run(args):
    if not args.split or not args.out:
        raise ValueError("Expected split and output paths")
    args.out.mkdir(exist_ok=True)
    split = np.load(args.split, allow_pickle=False)
    sources = {}
    totals = dict.fromkeys(COUNTS, 0)
    for name in sorted(split.files):
        meta = json.loads((args.root/(name+".json")).read_bytes())
        domain = name.split("-")[0]
        if totals[domain]!=meta["offset"] or len(split[name])!=meta["rows"] or np.any(split[name]>1):
            raise ValueError("Invalid split")
        totals[domain] += meta["rows"]
        sources[name] = meta
    if totals != COUNTS:
        raise ValueError("Incomplete corpus")
    model, base, codes, delta = load(args.model, args.dll)
    diff = torch.from_numpy(delta.reshape(32,64,512).transpose(0,2,1).copy()).float().cuda()
    root = Path(__file__).resolve().parents[2]
    paths = [Path(__file__),Path(__file__).with_name("granite_experiment.py"),
             root/"evaluation/granite_stream.py",root/"evaluation/granite_stream_eval.py",
             root/"scripts/granite_split.py",root/"tests/reference/granite_probe.py",
             root/"tests/reference/trellis.py",root/"tools/qwen3_ldlq.py",
             root/"tools/qwen3_trellis.py", root/"tools/vk_engine.py"]
    recipe = dict(split=file_digest(args.split), sources=digest(sources), bank=checksum(codes),
                  delta=checksum(delta), base=checksum(base), dll=file_digest(args.dll), gpu=GPU,
                  torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                  vulkan=file_digest(Path(os.environ["QWEN_NANO_DLL"])),
                  scripts={str(p.relative_to(root)):file_digest(p) for p in paths},
                  fit_batch=128, dev_batch=64, shuffle_seed=732, random_seed=733)
    release(args.out/"recipe.json",recipe)

    def shard(name, dev):
        path = args.root/(name+".npz")
        if file_digest(path)!=sources[name]["sha256"]:
            raise ValueError(path)
        with np.load(path,allow_pickle=False) as data:
            lengths = data["lengths"]
            keep = (split[name]==int(dev)) & (lengths>0)
            n = int(lengths[keep].sum())
            info = dict(rows=int(keep.sum()), tokens=n, utf8=int(data["sizes"][keep].sum()))
            return windows(data["ids"],lengths,keep,64 if dev else 128), info, keep

    def audit(entry, stats_path, identifier):
        if entry["experiment"]!=identifier or entry["sha256"]!=file_digest(stats_path):
            raise ValueError("Checkpoint does not match experiment")

    identifier = digest(recipe)
    gram = np.zeros((2,16,128,128))
    coact = np.zeros((32,32),dtype=np.int64)
    fit_count = dev_count = 0
    start = perf_counter()
    # Each complete shard has a separately checksummed checkpoint. Never mix runs.
    for i,name in enumerate(sources):
        path = args.out/(name+".npz")
        marker = path.with_suffix(".json")
        if not marker.exists():
            batches, info, _ = shard(name,False)
            g, cts, tokens = stats(model,diff,batches,732+i)
            if tokens!=info["tokens"]:
                raise ValueError("Missing fit tokens")
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as target:
                np.savez(target, gram=g, counts=cts)
            tmp.replace(path)
            release(marker,dict(experiment=identifier, sha256=file_digest(path), **info))
        entry = json.loads(marker.read_bytes())
        audit(entry,path,identifier)
        with np.load(path,allow_pickle=False) as checkpoint:
            gram += checkpoint["gram"]
            coact += checkpoint["counts"]
        fit_count += entry["tokens"]
        print("fit", name, i+1, len(sources), fit_count, round(perf_counter()-start,1), flush=True)

    choices, pairs, energies = choose_all(gram,coact)
    products = {k:product(base,codes,v) for k,v in choices.items()}
    fit = dict(recipe=identifier, tokens=fit_count, pairs=pairs, counts=coact.tolist(),
               energy=energies, choices={k:v.tolist() for k,v in choices.items()},
               payloads={k:checksum(p) for k,p in products.items()},
               joint_vs_independent=int(np.any(products["joint"]!=products["independent"],axis=2).sum()))
    release(args.out/"fit.json",fit)
    weights = {k:torch.from_numpy(reconstruct(p,args.dll)).to("cuda",dtype=torch.bfloat16)
               for k,p in products.items()}
    evaluation_id = digest(fit)
    kl = {k:[] for k in weights}
    groups, hashes = [], []
    for i,name in enumerate(sources):
        out = args.out/(name+".dev.json")
        batches, info, keep = shard(name,True)
        if not info["rows"]:
            continue
        if not out.exists():
            values = score(model, weights, batches, info["rows"])
            release(out,dict(fit=evaluation_id,kl=values,**info))
        entry = json.loads(out.read_bytes())
        if entry["fit"]!=evaluation_id or any(entry[k]!=v for k,v in info.items()):
            raise ValueError("Development mismatch")
        with np.load(args.root/(name+".npz"),allow_pickle=False) as data:
            groups.extend(data["groups"][keep].tolist())
            hashes.extend(data["hashes"][keep].tolist())
        for arm in kl:
            v = entry["kl"][arm]
            if len(v)!=info["rows"] or not np.isfinite(v).all() or min(v)<0:
                raise ValueError("Invalid KL")
            kl[arm].extend(v)
        dev_count += info["tokens"]
        print("dev",name,i+1,len(sources),dev_count,round(perf_counter()-start,1),flush=True)
    if fit_count+dev_count!=sum(x["tokens"] for x in sources.values()):
        raise ValueError("Incomplete corpus pass")
    means = {k:float(np.mean(v)) for k,v in kl.items()}
    # Resample source groups with replacement, keeping per-document weights.
    _, cluster = np.unique(partition(groups,hashes,components=True),return_inverse=True)
    delta = np.subtract(kl["joint"],kl["independent"])
    sums = np.bincount(cluster,weights=delta)
    counts = np.bincount(cluster)
    rng = np.random.default_rng(731)
    draws = []
    for _ in range(200):
        take = rng.integers(len(sums),size=(100,len(sums)))
        draws.extend(sums[take].sum(1)/counts[take].sum(1))
    ci = np.percentile(draws,[2.5,97.5]).tolist()
    report = dict(fit=evaluation_id, fit_tokens=fit_count, dev_tokens=dev_count,
                  dev_documents=len(groups), dev_groups=len(sums), means=means,
                  joint_minus_independent=float(delta.mean()), ci95=ci,
                  expand=ci[1]<0 and means["joint"]<=means["base"])
    release(args.out/"summary.json",report)
    print(report,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","model","dll","check","split","out"):
        parser.add_argument("--"+key,type=Path,required=key in ("root","model","dll"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        if args.check:
            check(args)
        else:
            run(args)
