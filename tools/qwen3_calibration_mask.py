"""Freeze the shared M04 mask on the first two M03 fit shards only."""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path

import numpy as np
import torch

import qwen3_transfer as m03
from evaluation.development import load_view
from evaluation.manifest import digest, file_digest, write_once
from quant_amd.device import certify_device
from quant_amd.diagonal import accumulate_diagonal, collect_diagonal
from quant_amd.model import Model
from quant_amd.sensitivity import Prefix
from quant_amd.units import COUNT, LAYERS, freeze_units, select_units, traces_sha256

PROTOCOL = m03.ROOT / "docs/validacion-amd/protocolo-v0.json"
SEED = 11
N = 16


def reference_sources():
    tools = m03.ROOT / "tools"
    files = [tools / name for name in ("qwen3_transfer.py", "amd_q2.py", "qwen3_calibrate.py")]
    files.extend(tools / "quant_amd" / f"{name}.py"
                 for name in ("sensitivity", "finetune", "model", "transfer", "curvature",
                              "batch_capture", "device"))
    return {path.name: file_digest(path) for path in files}


def reference_shards(reference, view, teacher):
    path = reference / "run.json"
    context = json.loads(path.read_bytes())
    run = digest(context)
    seeds = {s: [m03.shard_seed(SEED, s, j) for j in range(len(view[s])//8)]
             for s in ("fit", "dev")}
    expected = dict(gguf=teacher, seed=SEED, shard_seeds=seeds,
                    units=[asdict(u) for u in m03.UNITS], view_sha256=digest(view),
                    fit_sha256=digest(view["fit"]), dev_sha256=digest(view["dev"]),
                    torch=torch.__version__, numpy=np.__version__, sources=reference_sources())
    if file_digest(path) != run or any(context[k] != v for k, v in expected.items()):
        raise ValueError("Mismatched M03 run, code, seed or development view")
    batches, hashes = [], {}
    for j in range(2):
        seed = seeds["fit"][j]
        docs = [Prefix(row["id"], row["tokens"]) for row in view["fit"][8*j:8*j+8]]
        path = reference / f"fit-{j:03d}.npz"
        # Require the existing archive before calling M03's shared validation.
        hashes[path.name] = file_digest(path)
        draws, _ = m03._shard(None, docs, m03.UNITS, seed, path, run)
        if len(draws) != 8 or any(d.weight != 1/8 for d in draws):
            raise ValueError("Expected eight equally weighted local draws")
        batches.append((docs, seed, draws))
    return batches, hashes, run, context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gguf", "view", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu", default="auto")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    view = load_view(args.view)
    protocol = json.loads(PROTOCOL.read_bytes())
    method = protocol["method"]
    if (tuple(method["pilot_layers"]) != LAYERS or method["pilot_units_per_layer"] != COUNT
            or method["n_fit_documents"][0] != N or method["development_seeds"][0] != SEED
            or method["block_weights"] != 64):
        raise ValueError("Unexpected pilot geometry or calibration design")
    teacher = protocol["local_reference"]["bf16_sha256"]
    if file_digest(args.gguf) != teacher:
        raise ValueError("Expected the reference BF16 GGUF")
    batches, hashes, run, context = reference_shards(args.reference, view, teacher)
    device = certify_device(args.gpu)
    identity = asdict(device)
    identity["vulkan"].pop("budget_bytes", None)
    if identity != context["device"]:
        raise ValueError("M03 device mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    model = Model(args.gguf, device=f"cuda:{device.hip_index}")
    try:
        # The same forward that supplies each trace also verifies positions and labels.
        totals = accumulate_diagonal(
            (collect_diagonal(model, docs, LAYERS, seed, expected_draws=draws)
             for docs, seed, draws in batches), expected_count=N)
    finally:
        del model
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    checksum = traces_sha256(totals)
    units = select_units(totals, protocol["local_reference"]["fixed_q4_0"])
    mask = freeze_units(args.out / "units.json", units, fit_sha256=context["fit_sha256"],
                        n=N, seed=SEED, traces_sha256=checksum)
    sources = [Path(__file__), m03.ROOT / "tools/quant_amd/diagonal.py",
               m03.ROOT / "tools/quant_amd/units.py"]
    report = dict(eligible_units_sha256=mask, traces_sha256=checksum, reference_sha256=run,
                  shards=hashes, gguf=teacher, protocol_sha256=file_digest(PROTOCOL),
                  fit_sha256=context["fit_sha256"], view_sha256=context["view_sha256"],
                  calibration_sha256=digest(view["fit"][:N]), n=N, seed=SEED,
                  shard_seeds=[seed for _, seed, _ in batches],
                  draws_sha256=digest([[asdict(d) for d in draws] for _, _, draws in batches]),
                  device=asdict(device), sources={p.name: file_digest(p) for p in sources})
    print("run_sha256", write_once(args.out / "run.json", report))
    print("eligible_units_sha256", mask)


if __name__ == "__main__":
    main()
