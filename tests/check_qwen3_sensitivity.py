"""Historical M03 smoke test. Compare sparse capture to full autograd on one draw."""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tests/reference")]
from evaluation.manifest import file_digest, write_once
from evaluation.replay import DOC
from quant_amd.device import certify_device
from quant_amd.model import Model, PROJS, mlp
from quant_amd.sensitivity import Block, Prefix, Unit, collect
from trellis import transform


# Fixed diagnostics, not the 160 units for calibration or candidate selection.
UNITS = {i: Unit(i, Block(199, 9), Block(199, 9), Block(23, 199 % 192))
         for i in (0, 1, 3, 18, 33)}


class AuditModel(Model):
    """Materialize full weight gradients only while checking a selected layer."""

    def layer(self, x, i, gains=None, observe=None):
        if observe is None or i not in UNITS:
            return super().layer(x, i, gains, observe)
        residual, z = self.attention(x, i)
        weights, kinds = self.ffn(i)

        def capture(projection):
            block = getattr(UNITS[i], projection)

            def hook(grad):
                row = grad[block.row:block.row+1].detach().cpu().double().numpy()
                self.reference[i, projection] = transform(row).reshape(-1, 64)[block.block]
            return hook

        for projection in PROJS:
            weights[projection].requires_grad_().register_hook(capture(projection))
        return residual + mlp(z, weights, kinds, gains, observe)


def compare(actual, expected):
    if actual.shape != (1, 192) or expected.shape != (192,):
        raise ValueError("unexpected gradient shape")
    norm = float(np.linalg.norm(expected))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("missing reference signal")
    error = actual[0] - expected
    blocks = {}
    for p, diff, ref in zip(PROJS, np.split(error, 3), np.split(expected, 3), strict=True):
        scale = float(np.linalg.norm(ref))
        blocks[p] = dict(norm=scale, max_abs=float(np.abs(diff).max()),
                         relative=float(np.linalg.norm(diff) / scale) if scale else None)
    return dict(relative=float(np.linalg.norm(error) / norm), norm=norm,
                max_abs=float(np.abs(error).max()), projections=blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", default="auto")
    args = parser.parse_args()
    protocol = json.loads((ROOT / "docs/validacion-amd/protocolo-v0.json").read_bytes())
    lock = json.loads((ROOT / "experiments/fisher/pilot-window.json").read_bytes())
    teacher = protocol["local_reference"]["bf16_sha256"]
    if file_digest(args.tokens) != lock["ids_sha256"] or file_digest(args.gguf) != teacher:
        raise ValueError("expected the historical development window and BF16 GGUF")
    args.out.mkdir(parents=True, exist_ok=False)
    report = certify_device(args.gpu)
    model = AuditModel(args.gguf, device=f"cuda:{report.hip_index}")
    model.reference = {}
    prefix = Prefix(DOC, np.fromfile(args.tokens, dtype="<i4"))
    bank = collect(model, [prefix], UNITS.values(), 11)
    rows = []
    for i, unit in UNITS.items():
        expected = np.concatenate([model.reference[i, p] for p in PROJS])
        rows.append(dict(unit=asdict(unit), **compare(bank.matrix(unit), expected),
                         checksums=[bank.fragment(unit, p).checksum for p in PROJS]))
    # Follow the pilot optimizer's ROCm teardown before publishing a completed probe.
    del model
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    result = dict(gguf=teacher, ids=lock["ids_sha256"], device=asdict(report), seed=11,
                  draw=asdict(bank.sample_ids[0]), rows=rows, torch=torch.__version__)
    print(write_once(args.out / "gradient.json", result))
    print("relative errors", [row["relative"] for row in rows])


if __name__ == "__main__":
    main()
