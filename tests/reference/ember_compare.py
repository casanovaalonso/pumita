"""Compare the packed Ember checkpoint with FP32 and routed precision controls."""
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from ember_eval import checkpoint, load_model, shard, data, torch, WEIGHTS, WINDOWS, REV, file_hash
from ember_packed import read_model, promoted_for, verify_plan
from evaluation.ember_tables import window_metrics


def check_challenger(base, path, record, root, sizes):
    from safetensors import safe_open
    from evaluation.ember_rco import final_mask, check_payload
    from ember_rco_teacher import verify_sample
    search = json.loads(record.read_bytes())
    verify_sample(search["teacher"])
    promoted = sorted(final_mask(search))
    with safe_open(str(path), framework="numpy") as archive:
        meta = archive.metadata()
        if (meta["rco_sha256"] != file_hash(record)
                or search["plan"] != file_hash(root / "candidates/plan.json")
                or meta["plan_sha256"] != search["plan"]
                or json.loads(meta["promoted"]) != promoted
                or json.loads(meta["sizes"]) != sizes):
            raise ValueError("Unmatched RCO checkpoint")
        with safe_open(str(base), framework="numpy") as original:
            before = set(json.loads(original.metadata()["promoted"]))
            check_payload(original, archive, before, set(promoted))
    return search


@torch.inference_mode()
def evaluate(root, path, output, challenger=None, record=None):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(6)
    plan = json.loads((root / "candidates/plan.json").read_bytes())
    sizes = verify_plan(path, root, plan)
    if (challenger is None) != (record is None):
        raise ValueError("Provide both the RCO checkpoint and search record")
    arms = ("importance", "uniform", "random")
    if challenger is not None:
        search = check_challenger(path, challenger, record, root, sizes)
        arms = ("importance", "rco")
    fit = json.loads((root / "fit.json").read_bytes())
    if file_hash(root / "fit.json") != plan["calibration"]:
        raise ValueError("Invalid calibration record")
    _, dev = data()
    batches = dev.split(16)
    start = perf_counter()
    model = load_model(checkpoint(), {**shard(1), **shard(2)}).cuda()
    # Cache final hidden states rather than the 17 GB teacher logit array.
    teacher = [model.hidden(batch.cuda())[0].cpu() for batch in batches]
    head = model.lm_head
    del model
    gc.collect()
    torch.cuda.empty_cache()
    metrics, windows, timings, upgrades = {}, {}, {}, {}
    timings["teacher"] = perf_counter()-start
    print("Teacher", timings["teacher"], flush=True)
    for arm in arms:
        tick = perf_counter()
        if arm == "importance":
            trial = read_model(path)
        elif arm == "rco":
            trial = read_model(challenger)
        else:
            original = None
            if arm == "random":
                original = load_model(checkpoint(), {**shard(1), **shard(2)})
            trial = read_model(path, (root, arm, original, plan))
            del original
        trial.cuda()
        if not all(torch.isfinite(p).all().item() for p in trial.parameters()):
            raise ValueError("Nonfinite decoded weights")
        print("Reloaded", arm, round(perf_counter()-tick, 1), flush=True)
        scores, baseline = [], []
        for j, (ids, hidden) in enumerate(zip(batches, teacher, strict=True)):
            ids = ids.cuda()
            logits = head(hidden.cuda())
            if arm == "importance":
                baseline.append(window_metrics(ids, logits, logits))
            scores.append(window_metrics(ids, logits, trial(ids)))
            del logits
            if (j+1) % 8 == 0:
                print(arm, (j+1)*16, round(perf_counter()-tick, 1), flush=True)
        del trial
        gc.collect()
        torch.cuda.empty_cache()
        for name, chunks in ((arm, scores), ("fp32", baseline)):
            if chunks:
                values = np.vstack(chunks)
                windows[name] = values.tolist()
                metrics[name] = dict(ppl=float(np.exp(values[:, 0].mean())), kl=float(values[:, 1].mean()))
        upgrades[arm] = search["promoted"] if arm == "rco" else sorted(promoted_for(plan, arm))
        timings[arm] = perf_counter()-tick
        print(metrics, flush=True)
        with output.with_suffix(f".{arm}.json").open("x") as f:
            json.dump(windows, f, allow_nan=False)
    result = dict(weights=WEIGHTS, source=REV, model_sha256=file_hash(path),
                  bytes=path.stat().st_size, payload=sizes, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  numpy=np.__version__, fit_tokens=fit["tokens"], importance_tokens=32768,
                  selected_fit_sha256=plan["selected_fit_sha256"], dev_sha256=WINDOWS[1],
                  dev_targets=dev.numel()-len(dev), calibration_seconds=fit["seconds"],
                  candidate_seconds=plan["seconds"], seconds=timings, dll=plan["dll"],
                  counts=fit["counts"], experts=upgrades, calibration_errors=plan["errors"],
                  metrics=metrics, window_nll_kl=windows)
    if challenger is not None:
        result.update(rco_sha256=file_hash(challenger), rco_bytes=challenger.stat().st_size,
                      search=search, search_sha256=file_hash(record))
    with output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
