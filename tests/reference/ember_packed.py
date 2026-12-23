"""Pack and reload the complete experimental Ember checkpoint."""
from collections import Counter
from contextlib import nullcontext
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from ember_eval import checkpoint, load_model, restore, shard, torch, WEIGHTS, REV, file_hash
from ember_candidates import gguf, levels, NAMES, Q4, Q8, LEVEL_HASH, unpack_low
from evaluation.ember_tables import encode_table, decode_table
from evaluation.ember_ldlq import policy, select

FORMAT = "ember-ldlq-v1"


def routed_key(i, name):
    return f"blocks.{i+1}.ffn.{name}"


def promoted_for(plan, arm):
    chosen = plan["promoted"]
    if chosen != select([a-b for a,b in plan["errors"]]) or len(plan["errors"]) != 736:
        raise ValueError("Invalid promotion manifest")
    if arm == "importance":
        return set(chosen)
    if arm == "uniform":
        return set()
    if arm == "random":
        return set(np.random.default_rng(20261222).permutation(736)[:len(chosen)].tolist())
    raise ValueError(arm)


def candidates(root, plan, i):
    path = root / "candidates" / f"{i}.npz"
    if file_hash(path) != plan["files"][i]:
        raise ValueError("Candidate hash mismatch")
    return np.load(path)


def pack_model(root, path, rco=None):
    if path.exists():
        raise FileExistsError(path)
    plan = json.loads((root / "candidates/plan.json").read_bytes())
    chosen = promoted_for(plan, "importance")
    if rco is not None:
        from evaluation.ember_rco import final_mask
        from ember_rco_teacher import verify_sample
        result = json.loads(rco.read_bytes())
        verify_sample(result["teacher"])
        if result["plan"] != file_hash(root / "candidates/plan.json"):
            raise ValueError("RCO used a different candidate library")
        chosen = final_mask(result)
    model = load_model(checkpoint(), {**shard(1), **shard(2)})
    arrays, sizes = {}, Counter()
    for key, tensor in model.state_dict().items():
        kind = policy(key, tensor.shape)
        if kind == "expert":
            continue
        w = tensor.numpy()
        if kind == "row4":
            w = np.frombuffer(encode_table(w, np.ones(len(w), dtype=bool)), "u1")
        elif kind == "q8":
            # Bound the transient buffers for the embedding and output head.
            w = np.concatenate([gguf.quants.quantize(w[k:k+2048], Q8)
                                for k in range(0, len(w), 2048)])
        arrays[key] = w
        sizes[kind] += w.nbytes
    for i, block in enumerate(model.blocks[1:]):
        with candidates(root, plan, i) as codes:
            for name in NAMES:
                orig = getattr(block.ffn, name)
                for e in range(32):
                    high = i*32 + e in chosen
                    buf = (gguf.quants.quantize(orig[e].T.contiguous().numpy(), Q4)
                           if high else codes[f"{e}.{name}"])
                    arrays[f"{routed_key(i,name)}.{e}"] = buf
                    sizes["q4" if high else "trellis"] += buf.nbytes
    metadata = dict(format=FORMAT, source=REV, model=WEIGHTS, levels=LEVEL_HASH,
                    plan_sha256=file_hash(root / "candidates/plan.json"),
                    promoted=json.dumps(sorted(chosen)), sizes=json.dumps(sizes))
    if rco is not None:
        metadata["rco_sha256"] = file_hash(rco)
    temp = path.with_suffix(".partial")
    if temp.exists():
        raise FileExistsError(temp)
    save_file(arrays, str(temp), metadata=metadata)
    temp.rename(path)
    print("Packed", path.stat().st_size, sizes, file_hash(path), flush=True)


def verify_plan(path, root, plan):
    with safe_open(str(path), framework="numpy") as archive:
        meta = archive.metadata()
        if (file_hash(root / "candidates/plan.json") != meta["plan_sha256"]
                or sorted(promoted_for(plan, "importance")) != json.loads(meta["promoted"])):
            raise ValueError("Packed checkpoint and allocation plan differ")
        return json.loads(meta["sizes"])


def read_model(path, control=None):
    """The importance arm uses only the saved file. Controls substitute routed bytes."""
    model = checkpoint()
    table = levels()
    state = {}
    with safe_open(str(path), framework="numpy") as archive:
        meta = archive.metadata()
        if (meta["format"], meta["source"], meta["model"], meta["levels"]) != (
                FORMAT, REV, WEIGHTS, sha256(table.tobytes()).hexdigest()):
            raise ValueError("Unknown format or lookup table")
        chosen = set(json.loads(meta["promoted"]))
        if control is not None:
            root, arm, original, plan = control
            chosen = promoted_for(plan, arm)
        for key, template in model.state_dict().items():
            kind = policy(key, template.shape)
            if kind == "expert":
                continue
            buf = archive.get_tensor(key)
            if kind == "row4":
                buf = decode_table(buf, *template.shape)
            elif kind == "q8":
                buf = gguf.quants.dequantize(buf, Q8)
            state[key] = torch.from_numpy(buf)
        for i in range(23):
            with (candidates(root, plan, i) if control is not None else nullcontext()) as codes:
                for name in NAMES:
                    key = routed_key(i, name)
                    shape = getattr(model.blocks[i+1].ffn, name).shape
                    tensor = torch.empty(shape, dtype=torch.float32)
                    for e in range(32):
                        high = i*32 + e in chosen
                        if control is None:
                            raw = archive.get_tensor(f"{key}.{e}")
                        elif high:
                            w = getattr(original.blocks[i+1].ffn, name)[e]
                            raw = gguf.quants.quantize(w.T.contiguous().numpy(), Q4)
                        else:
                            raw = codes[f"{e}.{name}"]
                        matrix = gguf.quants.dequantize(raw, Q4) if high else unpack_low(raw, shape[1], table)
                        tensor[e].copy_(torch.from_numpy(matrix.T))
                    state[key] = tensor
    return restore(model, state)


if __name__ == "__main__":
    torch.set_num_threads(4)
    pack_model(*map(Path, sys.argv[1:]))
