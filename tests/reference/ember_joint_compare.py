"""Score a scale-only Ember challenger against RCO and the original FP32 teacher."""
import gc
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np


EXPERT = re.compile(r"blocks\.(\d+)\.ffn\.(w_gate|w_up|w_down)\.(\d+)")


def check_blocks(a, b, q4):
    a, b = a.reshape(-1, 18), b.reshape(-1, 18)
    if not np.array_equal(a[:, 2:], b[:, 2:]):
        raise ValueError("Packed symbols changed")
    old, new = (x[:, :2].copy().view("<f2").ravel() for x in (a, b))
    if not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError("Invalid scale")
    if q4:
        if np.any(np.signbit(old) != np.signbit(new)) or np.any((old == 0) != (new == 0)):
            raise ValueError("Q4 sign or zero changed")
    elif np.any(old <= 0) or np.any(new <= 0):
        raise ValueError("Invalid Trellis scale")
    # Compare against the representable endpoints, including subnormal FP16.
    mag = abs(old.astype("f4"))
    with np.errstate(over="ignore"):
        low, high = (mag * .8).astype("<f2"), (mag * 1.2).astype("<f2")
    if np.any(abs(new) < low) or np.any(abs(new) > high):
        raise ValueError("Scale gain outside the rounded bounds")
    return int(np.count_nonzero(old != new))


def verify_fold(original, actual, gains):
    expected = (original.astype("f4") * gains[:,None]).astype("<f2")
    if not np.array_equal(expected.view("<u2"), actual.view("<u2")):
        raise ValueError("Saved scales disagree with fitted row gains")


def check_pair(base, trial, gains=None):
    """Check all bytes, using offsets from the hash-pinned baseline only."""
    a, b = (np.memmap(path, mode="r", dtype="u1") for path in (base, trial))
    start = 8 + int.from_bytes(a[:8], "little")
    if a.size != b.size or not np.array_equal(a[:start], b[:start]):
        raise ValueError("File size or header changed")
    header = json.loads(a[8:start].tobytes())
    promoted = set(json.loads(header.pop("__metadata__")["promoted"]))
    changes = dict(w_gate=0, w_up=0, w_down=0)
    pos = start
    for name in sorted(header, key=lambda k: header[k]["data_offsets"]):
        left, right = header[name]["data_offsets"]
        if start + left != pos:
            raise ValueError("Noncontiguous payload")
        pos = start + right
        x, y = a[start+left:pos], b[start+left:pos]
        match = EXPERT.fullmatch(name)
        if match:
            block, proj, idx = match.groups()
            q4 = (int(block)-1)*32 + int(idx) in promoted
            changes[proj] += check_blocks(x, y, q4)
            if gains is not None:
                offsets = {"w_gate": slice(512), "w_up": slice(512,1024), "w_down": slice(1024,2048)}
                g = gains[int(block)-1, int(idx), offsets[proj]]
                old, new = (v.reshape(len(g), -1, 18)[:,:,:2].copy().view("<f2")[:,:,0]
                            for v in (x,y))
                verify_fold(old,new,g)
        elif not np.array_equal(x, y):
            raise ValueError(f"Unmatched tensor {name}")
    if pos != a.size:
        raise ValueError("Incomplete coverage")
    return changes


def summarize(values):
    return dict(ppl=float(np.exp(values[:, 0].mean())), kl=float(values[:, 1].mean()))


def validate_run(base, trial, mode, reference):
    from ember_eval import file_hash
    from evaluation.ember_joint import same_teacher
    meta = json.loads((trial.parent / "fit.json").read_bytes())
    path = trial.parent / "gains.npy"
    if (meta["mode"] != mode or meta["baseline"] != reference["rco_sha256"]
            or meta["output"] != file_hash(trial) or meta["gains"] != file_hash(path)
            or not same_teacher(meta["teacher"],reference["search"]["teacher"])
            or (meta["steps"],meta["batch"],len(meta["trace"])) != (480,18,480)):
        raise ValueError("Mismatched experiment")
    gains = np.load(path,allow_pickle=False)
    if (gains.shape != (23,32,2048) or gains.dtype != np.float32
            or not np.isfinite(gains).all() or gains.min() < .8 or gains.max() > np.float32(1.2)):
        raise ValueError("Bad fitted gains")
    changes = check_pair(base,trial,gains)
    changed = {k for k,v in changes.items() if v}
    if changed != ({"w_down"} if mode == "down" else set(changes)):
        raise ValueError("Wrong set of changed projections")
    print(mode, "changed scales", changes, flush=True)
    return dict(fit=meta, changed_scales=changes)


def evaluate(base, trial, output, control=None):
    from ember_eval import checkpoint, load_model, shard, data, torch, WEIGHTS, WINDOWS, REV, file_hash
    from ember_packed import read_model
    from evaluation.ember_tables import window_metrics

    start = perf_counter()
    if output.exists():
        raise FileExistsError(output)
    reference = json.loads(Path("results/trellis-amd/ember-rco-dev.json").read_bytes())
    original_hash = file_hash(base)
    if original_hash != reference["rco_sha256"] or reference["dev_sha256"] != WINDOWS[1]:
        raise ValueError("Expected the measured Ember RCO baseline and split")
    paths = {"rco":base, "joint":trial}
    if control is not None:
        paths["down"] = control
    runs = {arm:validate_run(base,path,arm,reference)
            for arm,path in paths.items() if arm != "rco"}
    trial_hash = runs["joint"]["fit"]["output"]
    changes = runs["joint"]["changed_scales"]
    torch.set_num_threads(6)
    _, dev = data()
    batches = dev.split(16)
    windows, metrics, seconds = {}, {}, {}
    with torch.inference_mode():
        tick = perf_counter()
        model = load_model(checkpoint(), {**shard(1), **shard(2)}).cuda()
        teacher = [model.hidden(batch.cuda())[0].cpu() for batch in batches]
        head = model.lm_head
        del model
        gc.collect()
        torch.cuda.empty_cache()
        seconds["teacher"] = perf_counter() - tick
        print("Teacher", seconds["teacher"], flush=True)
        for arm, path in paths.items():
            tick = perf_counter()
            model = read_model(path).cuda()
            if not all(torch.isfinite(p).all().item() for p in model.parameters()):
                raise ValueError("Nonfinite decoded weights")
            scores, baseline = [], []
            for j, (ids, hidden) in enumerate(zip(batches, teacher, strict=True)):
                ids = ids.cuda()
                logits = head(hidden.cuda())
                if arm == "rco":
                    baseline.append(window_metrics(ids, logits, logits))
                scores.append(window_metrics(ids, logits, model(ids)))
                del logits
                if (j + 1) % 8 == 0:
                    print(arm, (j+1)*16, round(perf_counter()-tick, 1), flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            for name, chunks in ((arm, scores), ("fp32", baseline)):
                if chunks:
                    values = np.vstack(chunks)
                    windows[name] = values.tolist()
                    metrics[name] = summarize(values)
            seconds[arm] = perf_counter()-tick
            print(metrics, flush=True)
    if file_hash(base) != original_hash or any(
            file_hash(paths[arm]) != run["fit"]["output"] for arm,run in runs.items()):
        raise ValueError("Model changed during evaluation")
    wins = (np.asarray(windows["joint"]) < windows["rco"]).sum(axis=0).tolist()
    report = dict(weights=WEIGHTS, source=REV, rco_sha256=original_hash, joint_sha256=trial_hash,
                  bytes=base.stat().st_size, changed_scales=changes, dev_sha256=WINDOWS[1],
                  dev_targets=dev.numel()-len(dev), gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, numpy=np.__version__, seconds=seconds,
                  elapsed_seconds=perf_counter()-start, metrics=metrics, window_nll_kl=windows, runs=runs,
                  joint_wins=dict(nll=wins[0], kl=wins[1]))
    with output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
