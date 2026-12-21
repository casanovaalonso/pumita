"""Run one stage of the Qwen3-8B AMD quantizer on a new GGUF."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from quant_amd.model import BUILD, Model, TYPE, PROJS, ffn_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("distill", "sequential", "fisher", "joint"):
        stage = stages.add_parser(name)
        stage.add_argument("output", type=Path)
        stage.add_argument("--source", type=Path, default=BUILD / "Qwen3-8B-Joint.gguf")
        stage.add_argument("--teacher", type=Path, default=BUILD / "Qwen3-8B-BF16.gguf")
        stage.add_argument("--ids", type=Path, default=BUILD / "qwen3-sum/ids.npy")
        stage.add_argument("--windows", type=int, default=2)
        stage.add_argument("--length", type=int, default=128)
        if name in ("distill", "joint"):
            stage.add_argument("--dev", type=int, default=1)
            stage.add_argument("--steps", type=int, default=2)
            stage.add_argument("--lr", type=float, default=0.001)
        if name in ("sequential", "joint"):
            stage.add_argument("--layers", type=int, nargs="+", default=list(range(36)))
            stage.add_argument(
                "--rows",
                type=int,
                default=128 if name == "joint" else None,
                help="Maximum rows to recode per matrix",
            )
        if name == "sequential":
            stage.add_argument("--viterbi", action="store_true")
            stage.add_argument(
                "--carry", type=float, default=0.0, help="Fraction of residual error to compensate"
            )
        if name == "fisher":
            stage.add_argument("--ffn-bpw", type=float, default=2.375)
    args = parser.parse_args()
    if not set(getattr(args, "layers", [])) <= set(range(36)):
        parser.error("Expected layer indices from 0 to 35")
    output = args.output
    log = output.with_suffix(".json")
    if (
        output.suffix != ".gguf"
        or output.exists()
        or log.exists()
        or output.with_suffix(".gguf.partial").exists()
    ):
        parser.error("Choose a new GGUF and report path")
    ids = np.load(args.ids)
    dev_count = getattr(args, "dev", 1)
    if (
        ids.shape != (64, 256)
        or not 1 <= args.windows <= 48
        or not 1 <= dev_count <= 16
        or not 2 <= args.length <= 256
    ):
        parser.error("Expected the 48 calibration and 16 development windows of qwen3_sum_inputs")
    train = ids[: args.windows, : args.length]
    dev = ids[48 : 48 + dev_count, : args.length]
    if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= 151936:
        parser.error("Invalid Qwen3 token IDs")
    if set(map(tuple, train)) & set(map(tuple, dev)):
        parser.error("Repeated train and development windows")
    start = time.monotonic()
    torch.manual_seed(42)
    teacher, student = Model(args.teacher), Model(args.source)
    if any(t.tensor_type not in (TYPE.BF16, TYPE.F32) for t in teacher.reader.tensors):
        parser.error("Teacher must be unquantized")
    if (
        teacher.reader.fields["tokenizer.ggml.tokens"].contents()
        != student.reader.fields["tokenizer.ggml.tokens"].contents()
    ):
        parser.error("Student and teacher token IDs differ")
    for i in range(teacher.depth):
        for p in PROJS:
            key = ffn_key(i, p)
            if teacher.tensors[key].tensor_type != TYPE.BF16:
                parser.error("Expected BF16 teacher FFNs")
    if args.stage == "distill":
        from quant_amd.finetune import distill

        metrics = distill(teacher, student, train, dev, output, args.steps, args.lr)
    elif args.stage == "sequential":
        from quant_amd.sequential import sequential

        metrics = sequential(
            teacher, student, train, output, args.layers, args.viterbi, args.rows, args.carry
        )
    elif args.stage == "fisher":
        from quant_amd.fisher import mixed

        metrics = mixed(teacher, student, train, output, args.ffn_bpw)
    elif args.stage == "joint":
        from quant_amd.joint import joint

        metrics = joint(
            teacher, student, train, dev, output, args.layers, args.rows, args.steps, args.lr
        )
    report = dict(
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        ids_sha256=hashlib.sha256(args.ids.read_bytes()).hexdigest(),
        elapsed_s=round(time.monotonic() - start, 2),
        bytes=output.stat().st_size,
        metrics=metrics,
    )
    log.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    del teacher, student
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print("Completed", log, report["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
