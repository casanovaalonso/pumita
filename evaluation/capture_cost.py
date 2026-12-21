"""Reconcile separately pinned pilot capture processes without treating a resume as a cold run."""
import math
from pathlib import Path
import re

from . import materialize, matrix as m
from .manifest import digest, file_digest


def _read(path, pin):
    return materialize._json(materialize._verified(path, pin))


def _stage(charge, seed, cached):
    n = charge["n"]
    if (any(type(charge[k]) is not int for k in ("seed", "n", "cached_shards", "captured_shards"))
            or charge["seed"] != seed or n not in m.METHOD["n_fit_documents"]
            or n <= 8*cached or charge["cached_shards"] != cached
            or charge["captured_shards"] != n//8 - cached or charge["resumed"] is not bool(cached)):
        raise ValueError("Incomplete or overlapping capture charges")
    device, wall = charge["device_seconds"], charge["wall_seconds"]
    peak, allocated, reserved = (charge[k] for k in (
        "peak_working_set_bytes", "torch_max_memory_allocated_bytes", "torch_max_memory_reserved_bytes"))
    if (not all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in (device, wall))
            or device > wall or not all(type(p) is int and p > 0 for p in (peak, allocated, reserved))
            or allocated > reserved):
        raise ValueError("Invalid capture process cost")
    return n


def _sha(value):
    return isinstance(value, str) and value != "0"*64 and re.fullmatch("[0-9a-f]{64}", value)


def _check_run(run, inputs, mask):
    summary, pins = inputs.summary, inputs.pins
    expected_sources = {"pilot_capture.py", "qwen3_transfer.py", "amd_q2.py", "qwen3_calibrate.py",
                        "model.py", "finetune.py", "sensitivity.py", "batch_capture.py", "units.py"}
    sources = run["sources"]
    if (type(run["seed"]) is not int or run["seed"] != pins.seed
            or run["mask_sha256"] != pins.eligible_units_sha256
            or run["teacher"] != m.REF["bf16_sha256"] or run["x"] != "last_causal_token_H64"
            or run["fit_sha256"] != pins.calibration_fit_sha256
            or not isinstance(run["device"], dict) or not run["device"]
            or any(not isinstance(run[k], str) or not run[k] or run[k] != summary[k]
                   for k in ("torch", "numpy"))
            or set(sources) != expected_sources or not all(map(_sha, sources.values()))
            or any(sources[k] != summary["sources"][k] for k in ("pilot_capture.py", "units.py"))):
        raise ValueError("Capture context differs from fit")
    report = materialize._json((Path(mask)/"run.json").read_bytes())
    expected = dict(gguf=run["teacher"], eligible_units_sha256=run["mask_sha256"],
                    view_sha256=summary["view_sha256"], **inputs.mask["calibration"])
    if (digest(report) != run["m04_sha256"] or report["fit_sha256"] != pins.calibration_fit_sha256
            or digest({k:report[k] for k in expected}) != digest(expected)):
        raise ValueError("Capture context differs from M04")


def _verify_resume(root, charge, inputs, shards, run_sha256, rows, mask):
    n = charge["n"]
    index = _read(root/f"index-{n:03}.json", charge["index_sha256"])
    pins = inputs.pins
    names = {f"fit-{i:03}.npz" for i in range(n//8)}
    if (set(index) != {"n", "shards", "run_sha256", "fit_sha256", "draws_sha256"}
            or not all(_sha(index[k]) for k in ("run_sha256", "fit_sha256", "draws_sha256"))
            or type(index["n"]) is not int or index["n"] != n or set(index["shards"]) != names
            or len(set(index["shards"].values())) != len(names)
            or any(index["shards"][k] != v for k, v in shards.items())
            or (run_sha256 is not None and run_sha256 != index["run_sha256"])):
        raise ValueError("Capture index is not a nested extension")
    for row in rows:
        _read(root/f"index-{row['n']:03}.json", row["index_sha256"])
    run = _read(root/"run.json", index["run_sha256"])
    if run_sha256 is None:
        _check_run(run, inputs, mask)
    if digest(run["device"]) != digest(charge["device"]):
        raise ValueError("Capture device differs from process")
    if n == pins.n:
        if index["fit_sha256"] != pins.fit_sha256 or index["draws_sha256"] != pins.draws_sha256:
            raise ValueError("Capture documents or draws differ from fit")
        # The final directory must contain the actual prefix, not merely its index.
        for name, pin in index["shards"].items():
            if file_digest(root/name) != pin:
                raise ValueError("Unverified capture shard")
    return index["shards"], index["run_sha256"]


def reconcile(inputs, cost, cost_sha256, previous_cost=(), *, mask=None):
    """Return one row per physical process. Preserve the v1 cold path without requiring raw shards."""
    entries = [*previous_cost, (cost, cost_sha256)]
    rows = []
    cached, shards, run_sha256 = 0, {}, None
    try:
        for path, pin in entries:
            path = Path(path)
            charge = _read(path, pin)
            n = _stage(charge, inputs.pins.seed, cached)
            if n > inputs.pins.n:
                raise ValueError("Capture exceeds fit size")
            if len(entries) > 1:
                shards, run_sha256 = _verify_resume(path.parent, charge, inputs, shards, run_sha256,
                                                     rows, mask)
            cached = n//8
            rows.append(dict(cost_sha256=pin, **{k:charge[k] for k in (
                "n", "index_sha256", "captured_shards", "cached_shards", "device_seconds",
                "wall_seconds", "peak_working_set_bytes", "torch_max_memory_reserved_bytes")}))
        if rows[-1]["n"] != inputs.pins.n or rows[-1]["index_sha256"] != inputs.summary["index_sha256"]:
            raise ValueError("Final capture does not match the fitted index")
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed capture evidence") from exc
    return rows
