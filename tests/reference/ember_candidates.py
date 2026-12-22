"""Build Ember's per-expert Trellis LDLQ and Q4_0 candidate library."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from ember_eval import checkpoint, load_model, shard, data, torch, WEIGHTS, WINDOWS, REV, file_hash
from evaluation.ember_ldlq import routed_rows, output_error, select
from qwen3_trellis import gguf, levels, init_device
from quant_amd.gguf_encoder import prepare_gram, encode
from trellis import inverse, decode, LEVEL_HASH

DLL = Path("build/nano_vulkan/Release/nano_vulkan.dll")
NAMES = ("w_gate", "w_up", "w_down")
Q4 = gguf.GGMLQuantizationType.Q4_0
Q8 = gguf.GGMLQuantizationType.Q8_0


def factor(matrix, n):
    if n < 1 or not np.isfinite(matrix).all():
        raise ValueError("Invalid moment")
    h = matrix.astype("f8") / n
    skew = np.linalg.norm(h - h.T) / np.linalg.norm(h)
    if not skew <= 1e-5:
        raise ValueError(f"Invalid Gram skew {skew}")
    return prepare_gram((h + h.T) * 0.5)


def unpack_low(buf, cols, table):
    rotated = decode(buf.reshape(-1, 18), table)[2].reshape(-1, cols)
    return inverse(rotated).astype("f")


def layer(device, table, moe, counts, x, stats):
    first, last = stats["first"], stats["last"]
    ids, gates = (torch.from_numpy(stats[k]) for k in ("ids", "gates"))
    if (not torch.isfinite(x).all() or not torch.isfinite(gates).all()
            or ids.shape != (32768, 4) or counts.sum() != 4*262144):
        raise ValueError("Invalid routing data")
    # Verify the retained rows still align with their original routes.
    scores = torch.sigmoid(moe.router(x))
    ranked = scores + moe.e_bias
    torch.testing.assert_close(ranked.gather(1, ids), ranked.topk(4).values,
                               rtol=2e-4, atol=1e-5)
    check_weights = scores.gather(1, ids)
    check_weights /= check_weights.sum(1, keepdim=True)
    torch.testing.assert_close(check_weights, gates, rtol=2e-4, atol=1e-5)
    packed, losses = {}, []
    for e, (rows, coeff) in enumerate(routed_rows(x, ids, gates, 32)):
        joint = factor(first[e], counts[e])
        down = factor(last[e], counts[e])
        orig, low, high = [], [], []
        for name, gram in zip(NAMES, (joint, joint, down), strict=True):
            # Ember multiplies X @ W. Quantize contiguous rows of W.T.
            w = getattr(moe, name)[e].T.contiguous().numpy()
            raw = encode(device, w, table, gram)
            q4 = gguf.quants.quantize(w, Q4)
            packed[f"{e}.{name}"] = raw
            for target, a in ((orig, w), (low, unpack_low(raw, w.shape[1], table)),
                              (high, gguf.quants.dequantize(q4, Q4))):
                target.append(torch.from_numpy(a).cuda().T)
        rows, coeff = rows.cuda(), coeff.cuda()
        losses.append([output_error(rows, coeff, orig, low), output_error(rows, coeff, orig, high)])
    return packed, np.array(losses)


@torch.inference_mode()
def build(root):
    torch.set_num_threads(4)
    start = perf_counter()
    meta = json.loads((root / "fit.json").read_bytes())
    if (meta["weights"], meta["fit"], meta["source"], meta["tokens"]) != (WEIGHTS, WINDOWS[0], REV, 262144):
        raise ValueError("Wrong calibration")
    model = load_model(checkpoint(), {**shard(1), **shard(2)})
    table = levels()
    if sha256(table.tobytes()).hexdigest() != LEVEL_HASH:
        raise ValueError("Unexpected level table")
    device = init_device(dll=str(DLL.resolve()))
    recipe = dict(calibration=file_hash(root / "fit.json"), dll=file_hash(DLL), levels=LEVEL_HASH)
    out = root / "candidates"
    out.mkdir(exist_ok=True)
    results = []
    try:
        for i in range(23):
            dest = out / f"{i}.npz"
            if not dest.exists():
                a, b = root / f"x{i}.npy", root / f"stats{i}.npz"
                for path in (a, b):
                    if file_hash(path) != meta["files"][path.name]:
                        raise ValueError(f"Bad checkpoint {path}")
                x = torch.from_numpy(np.load(a))
                with np.load(b) as stats:
                    blocks, losses = layer(device, table, model.blocks[i+1].ffn,
                                           np.asarray(meta["counts"][i]), x, stats)
                if not np.isfinite(losses).all():
                    raise ValueError("Nonfinite candidate loss")
                with dest.with_suffix(".tmp").open("wb") as stream:
                    np.savez(stream, **blocks, losses=losses, recipe=json.dumps(recipe))
                dest.with_suffix(".tmp").rename(dest)
            with np.load(dest) as item:
                if json.loads(str(item["recipe"])) != recipe:
                    raise ValueError("Stale candidates")
                results.extend(item["losses"].tolist())
            print(i + 1, "/ 23", round(perf_counter()-start, 1), flush=True)
    finally:
        device.close()
    gains = [a-b for a,b in results]
    selected = 8*np.arange(2048) + np.random.default_rng(20261222).integers(8, size=2048)
    fit, _ = data()
    recipe.update(errors=results, promoted=select(gains), seconds=perf_counter()-start,
                  selected_fit_sha256=sha256(fit[selected].numpy().tobytes()).hexdigest(),
                  files=[file_hash(out / f"{i}.npz") for i in range(23)])
    with (out / "plan.json").open("x") as stream:
        json.dump(recipe, stream, allow_nan=False)
    print("Promotions", len(recipe["promoted"]))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
