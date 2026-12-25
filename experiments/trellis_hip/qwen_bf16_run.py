"""Run the BF16 teacher and the HIP encoder sequentially in isolated processes."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from qwen_bf16_shards import _unique, verify_inventory
from qwen_h64 import load_levels
from qwen_h64_contract import BASE_HEADER, FORMAT, reference, validate_manifest
from qwen_hip_sdk import check_sdk
from qwen_bf16_encode import FIT_SHA256, TABLE_SHA256, atomic_write

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent


def log(*message):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *message, flush=True)


def call(name, env, *args):
    log(name, *args)
    subprocess.run([sys.executable, "-B", "-u", str(SCRIPTS/name), *map(str, args)],
                   check=True, env=env, cwd=ROOT)


def main(args):
    import msvcrt
    root, out = args.root.resolve(), args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    with (out/"gpu.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        log("Exclusive worker", os.getpid())
        run(args, root, out)


def check_chain(directory, inv, batch, fit, *, teacher_hip=None):
    """Reject orphaned captures before the worker can reuse any bank."""
    completed = 0
    expected = dict(batch=batch, tokens=262144, fit_sha256=fit, revision=inv["revision"],
                    index_sha256=inv["index_sha256"])
    if teacher_hip is not None:
        expected.update(torch="2.9.1+rocm7.2.1", hip_runtime=70253211, hip_sha256=teacher_hip)
    parent = None
    for i in range(40):
        path = directory / f"layer-{i:02}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_bytes(), object_pairs_hook=_unique)
        if not isinstance(record, dict):
            raise ValueError(f"Invalid capture receipt at layer {i}: expected a JSON object")
        if i == 0:
            for key in ("teacher", "torch", "transformers"):
                if not isinstance(record.get(key), str) or not record[key]:
                    raise ValueError(f"Missing teacher provenance: {key}")
                expected.setdefault(key, record[key])
        fields = dict(expected, layer=i, parent_residual=parent)
        if i != completed or any(k not in record or type(record[k]) is not type(v) or record[k] != v
                                 for k, v in fields.items()):
            raise ValueError(f"Incompatible capture chain at layer {i}")
        parent = record.get("residual_sha256")
        if not isinstance(parent, str) or not re.fullmatch("[0-9a-f]{64}", parent):
            raise ValueError(f"Invalid residual digest at layer {i}")
        completed += 1
    return completed


def prepare_inputs(args, out):
    """Check inputs before scanning the checkpoint or starting either GPU worker."""
    encoder = args.encoder.resolve()
    hip = args.hip.resolve()
    runtime = (args.teacher_runtime or out/"runtime").resolve()
    check_sdk(hip/"bin")
    library = encoder/"trellis_tiled.dll"
    if not library.is_file() or not library.stat().st_size:
        raise ValueError(f"Missing or empty dependency: {library}")
    if args.teacher_runtime and not runtime.is_dir():
        raise ValueError(f"Missing teacher runtime: {runtime}")
    if not re.fullmatch(r"[0-9]+", args.encoder_device):
        raise ValueError("Select exactly one HIP encoder device by ordinal")
    load_levels()
    corpus = (args.corpus_export or out/"corpus").resolve()
    mode = "--verify-export" if args.corpus_export else "--verify"
    base = os.environ.copy()
    base.update(OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="6", HF_HUB_OFFLINE="1")
    teacher = dict(base, HIP_PATH=str(hip), ROCM_PATH=str(hip))
    teacher["PATH"] = str(hip/"bin") + os.pathsep + base["PATH"]
    teacher.pop("HIP_VISIBLE_DEVICES", None)
    teacher["PYTHONPATH"] = os.pathsep.join(map(str, [runtime, hip.parent, SCRIPTS, ROOT]))
    enc = dict(base, HIP_VISIBLE_DEVICES=args.encoder_device, HIP_PATH=str(hip), ROCM_PATH=str(hip),
               PYTHONPATH=str(SCRIPTS))
    enc["PATH"] = str(hip/"bin") + os.pathsep + enc["PATH"]
    call("qwen_bf16_corpus.py", teacher, mode, "--out", corpus)
    return teacher, enc, corpus, encoder


def run(args, root, out):
    teacher, enc, corpus, encoder = prepare_inputs(args, out)
    if args.check_inputs:
        log("Checked corpus, codebook and file presence only. Model and GPU not tested.")
        return
    inventory = out/"inventory.json"
    while True:
        inv = verify_inventory(root, inventory, partial=True)
        if inv["complete"]:
            break
        log("Waiting for verified BF16 files", len(inv["shards"]), "/33, index", bool(inv["index_sha256"]))
        if not args.wait:
            raise RuntimeError("BF16 download is incomplete")
        time.sleep(60)
    if shutil.disk_usage(out).free < 70 * 2**30 and not (out/"capture").exists():
        raise RuntimeError("Insufficient space for 40 teacher captures, rolling states and banks")
    with check_sdk(args.hip.resolve()/"bin").open("rb") as file:
        teacher_hip = hashlib.file_digest(file, "sha256").hexdigest()
    check_chain(out/"capture", inv, args.batch, FIT_SHA256, teacher_hip=teacher_hip)
    forward = ("--root", root, "--out", out, "--corpus", corpus)
    # Exercise Gated DeltaNet, on-demand PLE and full attention before the full sweep.
    call("qwen_bf16_forward.py", teacher, *forward,
         "--windows", 2, "--stop", 4, "--batch", 2)
    banks = out/"banks"
    hashes = {}
    for i in range(40):
        if not (out/"capture"/f"layer-{i:02}.json").exists():
            call("qwen_bf16_forward.py", teacher, *forward,
                 "--stop", i+1, "--batch", args.batch)
        call("qwen_bf16_encode.py", enc, "--root", root, "--inventory", inventory,
             "--capture", out/"capture", "--layer", i, "--out", banks, "--encoder", encoder)
        receipt = json.loads((banks/f"layer-{i:02}.json").read_bytes(), object_pairs_hook=_unique)
        hashes[str(i)] = receipt["bank_sha256"]
        log("Ready", i, hashes[str(i)], "unseen", receipt["unseen"])
    if check_chain(out/"capture", inv, args.batch, FIT_SHA256, teacher_hip=teacher_hip) != 40:
        raise ValueError("Missing teacher receipt")
    payload = dict(format=FORMAT, table_sha256=TABLE_SHA256,
                   base_header_sha256=BASE_HEADER, layers=hashes)
    validate_manifest(payload)
    target = banks/"manifest.json"
    if target.exists():
        if reference(banks)[0] != payload:
            raise ValueError("Existing manifest disagrees with validated layers")
    else:
        atomic_write(target, json.dumps(payload, indent=2).encode())
    log("40 banks ready", hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"build/Qwen4-35B-A3B-BF16")
    p.add_argument("--out", type=Path, default=ROOT/"build/qwen4-bf16-full")
    p.add_argument("--hip", type=Path, required=True, help="HIP 7.2.1 SDK for the compiled encoder")
    p.add_argument("--encoder-device", required=True, help="HIP device for the compiled encoder")
    p.add_argument("--encoder", type=Path, default=ROOT/"build/trellis-hip/qwen-quality/hip721/refined",
                   help="Directory containing the refined circular trellis_tiled.dll")
    p.add_argument("--teacher-runtime", type=Path, help="Local Python packages for the teacher")
    p.add_argument("--corpus-export", type=Path,
                   help="Verify and use pinned exported windows instead of rebuilding from sources")
    p.add_argument("--check-inputs", action="store_true",
                   help="Check corpus, codebook and dependency paths without loading HIP or weights")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--wait", action="store_true", help="Verify new HF files as they arrive")
    main(p.parse_args())
