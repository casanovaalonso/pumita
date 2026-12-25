"""Resume the three-way development comparison in bounded, disposable score chunks."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from qwen_bf16_encode import ROOT, atomic_write, digest
from qwen_bf16_metrics import compare
from qwen_caldera_eval import ENGINE, EVAL, MODELS, WINDOW_BYTES, WORK
from qwen_h64_switch import segment_identity, validate

HERE = Path(__file__).resolve().parent
DATA = WORK/"paired-development"
PAIRS = (("bf16", "stq"), ("bf16", "h64"), ("stq", "h64"))
CHUNK = 64
TOTAL = 2048


def aggregate(records):
    if not records or any(r["positions"] <= 0 for r in records):
        raise ValueError("Missing scored positions")
    total = sum(r["positions"] for r in records)
    metrics = {}
    for key in ("nll_reference", "nll_candidate", "kl_reference_to_candidate", "top1_agreement"):
        value = math.fsum(r[key]*r["positions"] for r in records)/total
        if not math.isfinite(value):
            raise ValueError("Nonfinite metric")
        metrics[key] = value
    return dict(positions=total, ppl_reference=math.exp(metrics["nll_reference"]),
                ppl_candidate=math.exp(metrics["nll_candidate"]), **metrics)


def execute(name, folder, start, switch=None, chunk_size=CHUNK):
    direct = name == "h64" and switch and start >= switch["start"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="6")
    if name == "bf16":
        path = folder/"bf16.bin"
        env.pop("HIP_VISIBLE_DEVICES", None)
        runtime = Path(env.get("H64_TEACHER_RUNTIME", WORK/"runtime"))
        env["PYTHONPATH"] = os.pathsep.join(map(str, (runtime, Path(env["HIP_PATH"]).parent, HERE)))
        args = [HERE/"qwen_bf16_reference.py", "--rows", path, "--out", WORK]
        if env.get("H64_BF16_ROOT"):
            args += ["--root", env["H64_BF16_ROOT"]]
    else:
        path = folder/name/"rows.bin"
        env["PYTHONPATH"] = os.pathsep.join(map(str, (HERE, ROOT/"tools")))
        args = [HERE/"qwen_caldera_eval.py", "--model", name, "--out", folder/name]
        if direct:
            args = [HERE/"qwen_h64_switch.py", "--transition", switch["path"],
                    "--receipt", switch["receipt"], "--out", folder/name]
    print("Starting", start, name, flush=True)
    subprocess.run([sys.executable, "-B", "-u", *args, "--start", str(start), "--count", str(chunk_size)],
                   env=env, cwd=ROOT, check=True)
    if path.stat().st_size != chunk_size*WINDOW_BYTES:
        raise ValueError("Incorrect score length")
    if direct and json.loads((folder/name/"run.json").read_bytes())["engine_sha256"] != switch["candidate"]:
        raise ValueError("H64 reader changed during scoring")
    return path


def validate_metric_coverage(metric, tokens, chunk_size):
    if (metric["positions"] != chunk_size*127 or len(metric["windows"]) != chunk_size
            or metric.get("first") != 128 or metric.get("window_size") != 256
            or metric.get("vocab") != 248320
            or metric.get("tokens_sha256") != sha256(tokens.astype("<i4").tobytes()).hexdigest()):
        raise ValueError("Incomplete or mismatched segment metrics")


def run(stop, transition=None, chunk_size=CHUNK):
    if chunk_size not in (1, 2, 4, 8, 16, 32, 64) or not 0 < stop <= TOTAL or stop % chunk_size:
        raise ValueError("Invalid chunk size or stop boundary")
    # The validated transition wrapper accepts only 64-window scoring segments.
    if transition and chunk_size != CHUNK:
        raise ValueError("H64 transitions require chunk size 64")
    switch = validate(transition.resolve()) if transition else None
    data = DATA if chunk_size == CHUNK else DATA/f"chunks-{chunk_size:02d}"
    data.mkdir(parents=True, exist_ok=True)
    eval_path = WORK/"corpus/eval.i32"
    hidden = WORK/"reference/hidden.bf16"
    last = json.loads((WORK/"reference/stage-39.json").read_bytes())
    from serve_qwen_h64 import SDK_DLLS, evaluation_environment
    env = evaluation_environment(ENGINE)
    if ("probe_start" in last or "probe_count" in last
            or last.get("hip_runtime") != 70253211 or last.get("hip_sha256") != SDK_DLLS["amdhip64_7.dll"]
            or last.get("torch") != "2.9.1+rocm7.2.1"):
        raise ValueError("Regenerate the BF16 evaluation reference with ROCm 7.2.1")
    if (digest(eval_path) != EVAL or not hidden.exists()
            or hidden.stat().st_size != TOTAL*256*2048*2 or digest(hidden) != last.get("sha256")):
        raise ValueError("Missing reference or development data")
    tokens = np.fromfile(eval_path, dtype="<i4").reshape(TOTAL, 256)
    identity = dict(sdk=SDK_DLLS, visible=env["HIP_VISIBLE_DEVICES"],
                    engine=digest(ENGINE), eval_sha256=EVAL, teacher=last["sha256"],
                    manifest=digest(WORK/"banks/manifest.json"),
                    packs={key: [path.stat().st_size, path.stat().st_mtime_ns] for key, path in MODELS.items()},
                    readers={file: digest(HERE/file) for file in ("qwen_bf16_metrics.py",
                             "qwen_bf16_reference.py", "qwen_caldera_eval.py")})
    if chunk_size != CHUNK:
        identity["packs"] = {key: digest(path) for key, path in MODELS.items()}
        identity["runner_sha256"] = digest(HERE/"qwen_caldera_pairs.py")
    names = [a+"_to_"+b for a, b in PAIRS]
    stats = {name: [] for name in names}
    for start in range(0, stop, chunk_size):
        output = data/f"chunk-{start:04}.json"
        expected = dict(identity=segment_identity(identity, switch, start), start=start, count=chunk_size)
        if output.exists():
            record = json.loads(output.read_bytes())
            if (any(record.get(k) != v for k,v in expected.items())
                    or record.get("chunk_size", CHUNK) != chunk_size):
                raise ValueError(f"Incompatible checkpoint {output}")
        else:
            if shutil.disk_usage(data).free < 3*chunk_size*WINDOW_BYTES + 12*2**30:
                raise RuntimeError("Insufficient space for bounded score scratch")
            folder = Path(tempfile.mkdtemp(prefix=f"run-{start:04}-", dir=data))
            paths = {m: execute(m, folder, start, switch, chunk_size) for m in ("bf16", "stq", "h64")}
            print("Comparing", start, flush=True)
            metrics = {a+"_to_"+b: compare(paths[a], paths[b], tokens[start:start+chunk_size]) for a,b in PAIRS}
            record = dict(**expected, chunk_size=chunk_size, run=folder.name, metrics=metrics,
                          row_hashes={k: digest(v) for k,v in paths.items()})
            atomic_write(output, json.dumps(record, allow_nan=False).encode())
            # Remove only this invocation's fresh raw scores after committing hashes and per-window metrics.
            for path in paths.values():
                if not path.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("Invalid scratch output")
                path.unlink()
        for name in names:
            metric = record["metrics"][name]
            validate_metric_coverage(metric, tokens[start:start+chunk_size], chunk_size)
            stats[name].append(metric)
        summary = dict(chunk_size=chunk_size, windows=start+chunk_size, total=TOTAL, metrics={k:aggregate(v) for k,v in stats.items()})
        if switch and start >= switch["start"]:
            summary["h64_transition"] = {k:v for k,v in switch.items() if k != "path"}
        progress = data/"progress.json"
        if not progress.exists() or json.loads(progress.read_bytes())["windows"] < start+chunk_size:
            print(json.dumps(summary), flush=True)
            atomic_write(progress, json.dumps(summary, indent=2, allow_nan=False).encode())


if __name__ == "__main__":
    import msvcrt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop", type=int, default=TOTAL)
    parser.add_argument("--chunk-size", type=int, default=CHUNK, choices=(1, 2, 4, 8, 16, 32, 64))
    parser.add_argument("--transition", type=Path, help="Verified H64-only ABBA receipt")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    with (DATA/"pairs.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run(args.stop, args.transition, args.chunk_size)
