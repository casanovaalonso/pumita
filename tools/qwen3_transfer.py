"""M03 development only. Five fixed diagnostic triples, no calibration selection."""
import argparse
from dataclasses import asdict, replace
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.manifest import digest, file_digest, write_once
from quant_amd.batch_capture import collect_batch
from quant_amd.device import certify_device
from quant_amd.model import Model, PROJS
from quant_amd.sensitivity import (Block, Draw, Fragment, GradientBank, Prefix, Unit,
                                   _checksum, _manifest)
from quant_amd.transfer import curve

UNITS = tuple(Unit(i, Block(199, 9), Block(199, 9), Block(23, 7))
              for i in (0, 1, 3, 18, 33))
CHUNK = 8


def prepare(view):
    """Adapt the approved handoff. load_view validates counts, identity, order and tokens."""
    return {s: [Prefix(row["id"], row["tokens"]) for row in view[s]] for s in ("fit", "dev")}


def shard_seed(seed, split, index):
    # Distinct streams across splits and replicas, retaining the first fit seed.
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected uint32 replica seed")
    return seed + ((2 * index + int(split == "dev")) << 32)


def _shard(model, docs, units, seed, path, run):
    context = dict(run=run, seed=seed, units=[asdict(u) for u in units],
                   documents=digest([asdict(doc) for doc in docs]))
    if not path.exists():
        bank = collect_batch(model, docs, units, seed)
        values = np.stack([f.values for f in bank.fragments])
        metadata = dict(context=context, draws=[asdict(d) for d in bank.sample_ids],
                        values_sha256=hashlib.sha256(values.tobytes()).hexdigest())
        # Publish only a closed archive. A new process can ignore incomplete .tmp files.
        tmp = path.with_suffix(f".{time.time_ns()}.tmp")
        with tmp.open("xb") as stream:
            np.savez(stream, values=values, metadata=json.dumps(metadata), checksum=digest(metadata))
        if sys.platform == "win32":
            tmp.rename(path)  # Windows refuses to overwrite an existing destination.
        else:
            path.hardlink_to(tmp)
            tmp.unlink()
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        values = data["values"]
        if (digest(meta) != data["checksum"].item() or meta["context"] != context
                or values.shape != (3 * len(units), len(docs), 64) or values.dtype != "<f8"
                or not np.isfinite(values).all()
                or meta["values_sha256"] != hashlib.sha256(values.tobytes()).hexdigest()):
            raise ValueError("Invalid M03 shard or mismatched run")
    draws = [Draw(**d) for d in meta["draws"]]
    for draw, doc in zip(draws, docs, strict=True):
        prefix = np.asarray(doc.tokens[:draw.position+1], dtype="<i8")
        if (doc.document_id != draw.document_id or not 128 <= draw.position <= 254
                or hashlib.sha256(prefix.tobytes()).hexdigest() != draw.prefix_sha256):
            raise ValueError("Draw does not match document")
    return draws, values


def capture(model, docs, units, seed, split, out, run):
    """Concatenate raw scores, then normalize by the entire split, never by shard."""
    samples, chunks = [], []
    for start in range(0, len(docs), CHUNK):
        index = start // CHUNK
        subseed = shard_seed(seed, split, index)
        path = out / f"{split}-{index:03d}.npz"
        cached = path.exists()
        begin = time.monotonic()
        draws, values = _shard(model, docs[start:start+CHUNK], units, subseed, path, run)
        samples.extend(replace(d, weight=1 / len(docs)) for d in draws)
        chunks.append(values)
        seconds = time.monotonic() - begin
        remaining = (768 if split == "fit" else 256) - len(samples)
        print(split, len(samples), "seed", subseed,
              "cached" if cached else f"{seconds:.2f}s ETA {seconds * remaining / CHUNK / 60:.1f}min",
              flush=True)
    draws = tuple(samples)
    manifest = _manifest(seed, draws)
    fragments = []
    keys = [(u, p) for u in units for p in PROJS]
    for (unit, projection), values in zip(keys, np.concatenate(chunks, axis=1), strict=True):
        values.flags.writeable = False
        checksum = _checksum(unit, projection, manifest, values)
        fragments.append(Fragment(unit, projection, draws, "H64", values, checksum))
    return GradientBank(seed, draws, tuple(fragments))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--first-shard", action="store_true")
    args = parser.parse_args()
    from evaluation.development import load_view

    view = load_view(args.view)
    parts = prepare(view)
    protocol = json.loads((ROOT / "docs/validacion-amd/protocolo-v0.json").read_bytes())
    teacher = protocol["local_reference"]["bf16_sha256"]
    if file_digest(args.gguf) != teacher:
        raise ValueError("Expected reference BF16 GGUF")
    seeds = {s: [shard_seed(args.seed, s, j) for j in range(len(rows)//CHUNK)]
             for s, rows in parts.items()}
    result = args.out / "transfer.json"
    if result.exists():
        raise FileExistsError(result)
    device = certify_device(args.gpu)
    identity = asdict(device)
    # certify_device rechecks live Vulkan budget on every invocation. It fluctuates.
    identity["vulkan"].pop("budget_bytes", None)
    sources = [Path(__file__), *(ROOT / "tools/quant_amd" / f"{k}.py"
                                 for k in ("sensitivity", "finetune", "model", "transfer", "curvature",
                                           "batch_capture", "device")),
               ROOT / "tools/amd_q2.py", ROOT / "tools/qwen3_calibrate.py"]
    context = dict(scope="M03 development only, five historical triples, not M04 selection",
                   gguf=teacher, seed=args.seed, shard_seeds=seeds, units=[asdict(u) for u in UNITS],
                   view_sha256=digest(view), fit_sha256=digest(view["fit"]), dev_sha256=digest(view["dev"]),
                   torch=torch.__version__, numpy=np.__version__, device=identity,
                   sources={path.name: file_digest(path) for path in sources})
    run = digest(context)
    manifest = args.out / "run.json"
    if args.out.exists():
        if file_digest(manifest) != run:
            raise ValueError("Existing output belongs to another run")
    else:
        args.out.mkdir(parents=True)
        write_once(manifest, context)

    write_once(args.out / f"vulkan-{time.time_ns()}.json", device.vulkan)
    model = Model(args.gguf, device=f"cuda:{device.hip_index}")
    try:
        if args.first_shard:
            capture(model, parts["fit"][:CHUNK], UNITS, args.seed, "fit", args.out, run)
            return
        banks = {s: capture(model, docs, UNITS, args.seed, s, args.out, run)
                 for s, docs in parts.items()}
    finally:
        del model
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    rows = [dict(unit=asdict(u), **curve(banks["fit"], banks["dev"], u)) for u in UNITS]
    checksums = {s: [f.checksum for f in bank.fragments] for s, bank in banks.items()}
    print(write_once(result, dict(run_sha256=run, checksums=checksums, rows=rows)))


if __name__ == "__main__":
    main()
