"""Check individual routed experts, before the router-weighted mixture."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

exe, gpu, build, ref, lamq = sys.argv[1:]
build, ref = Path(build), Path(ref)
sys.path.insert(0, lamq)
from runtime_cuda.mistral5 import arch, codecs

data = Path(__file__).resolve().parents[1] / "data/l5"
torch.set_num_threads(4)
maxima = {}


def run(output, *args, rejected=None):
    output.unlink(missing_ok=True)
    p = subprocess.run([exe, gpu, build, ref, *args], text=True, capture_output=True, timeout=90)
    if "VULKAN ERROR" in p.stderr or (rejected is None and p.returncode):
        raise RuntimeError(p.stdout + p.stderr)
    if rejected and (p.returncode != 1 or rejected not in p.stderr or output.exists()):
        raise AssertionError(f"Expected rejection: {rejected}, got {p.returncode} {p.stderr}")


def check(name, stage, got, expected, tolerance):
    if got.shape != expected.shape:
        raise ValueError(f"{name}/{stage}: shape {got.shape} != {expected.shape}")
    diff = (got.double() - expected.double())
    norm = expected.double().norm().item()
    error = diff.norm().item() / norm if norm else diff.abs().max().item()
    limit = tolerance if norm else 1e-6
    if not torch.isfinite(diff).all() or error > limit:
        path = build / "first-expert-failure.pt"
        torch.save(dict(name=name, stage=stage, expected=expected, got=got), path)
        raise AssertionError(f"{name}/{stage}: {error} > {limit}, saved {path}")
    key = (name.split('/')[0], stage, "relative_l2" if norm else "max_abs")
    maxima[key] = max(maxima.get(key, 0), error)


def read(path, dtype=torch.float32):
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=dtype).float()


def activation_test(tmp):
    for bad in (float("nan"), float("inf"), -float("inf")):
        torch.full((4096,), bad).numpy().tofile(tmp / "x")
        run(tmp / "y", "activate", "fp32", tmp / "x", tmp / "y", rejected="nonfinite")
    # Positive saturation, the knee of tanh, negative inputs and BF16 roundoff.
    x = torch.linspace(-128, 128, 4096)
    for mode, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        inputs = x.to(dt)
        inputs.float().numpy().tofile(tmp / "x")
        run(tmp / "y", "activate", mode, tmp / "x", tmp / "y")
        expected = arch.clamped_relu2(inputs, 16., routed=True).float()
        if mode == "bf16" and torch.equal(expected, arch.clamped_relu2(inputs, 16., routed=False).float()):
            raise AssertionError("BF16 probe cannot distinguish the two rounding paths")
        check(mode + "/probe", "clamp", read(tmp / "y"), expected, 0 if mode == "bf16" else 1e-5)


def packed_check(name, eid, latent, stages, table, dt):
    # Isolate each GEMV from upstream error by using its actual input.
    # The independent CPU path uses upstream unpacking and FP32 GEMV.
    with (data / "experts_layer_05.bin").open("rb") as bank:
        stride = codecs.expert_bytes(768, 4096, "rtr2")
        bank.seek(eid * stride)
        raw = torch.frombuffer(bytearray(bank.read(stride)), dtype=torch.uint8)[None]
    parts = iter(codecs.batch_parts(raw, 768, 4096, "rtr2"))
    h, act, output = stages
    for stage, x, got in (("w1", latent, h), ("w2", act, output)):
        words, scales = next(parts)[0], next(parts)[0]
        ids = codecs.unpack_periodic_trellis_u32(words, x.numel(), (2,))
        expected = ((table[ids] @ codecs.rotate(x)) * scales.float()).to(dt).float()
        check(name, stage + "_isolated", got, expected, 1e-4 if dt == torch.float32 else 1e-3)
    expected_act = arch.clamped_relu2(h.to(dt), 16., routed=True).float()
    check(name, "activation_isolated", act, expected_act, 1e-5 if dt == torch.float32 else 1e-3)


def experts(tmp):
    table = torch.load(data / "codebooks.pt", map_location="cpu", weights_only=True)["rtr2"].float()
    cases = json.loads((ref / "index.json").read_text())["cases"]
    for mode, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        for case in ("seed42", "seed43", "seed44", "zeros", "impulse", "saturation"):
            key = f"{mode}/{case}"
            ids = cases[key]["stages"]["routed/ids"]
            base = ref / key / "routed"
            latent = read(base / "latent", dt)
            latent.numpy().tofile(tmp / "x")
            run(tmp / "y", "expert", mode, data, tmp / "x", tmp / "y", *map(str, ids))
            values = read(tmp / "y")
            if values.numel() != 10 * (4096 + 4096 + 768):
                raise AssertionError(f"{key}: incomplete outputs")
            for pos, (eid, sample) in enumerate(zip(ids, values.reshape(10, -1), strict=True)):
                name = f"{pos:02d}_{eid}"
                stages = sample.split([4096,4096,768])
                for stage, got in zip(("w1", "activation", "w2"), stages, strict=True):
                    expected = read(base / "experts" / name / stage, dt)
                    limit = 1e-4 if stage != "activation" else 5e-4
                    check(f"{key}/{name}", stage, got, expected, limit if mode == "fp32" else 1e-2)
                packed_check(f"{key}/{name}", eid, latent, stages, table, dt)
            print(key, "checked", ids)


with tempfile.TemporaryDirectory() as td:
    activation_test(Path(td))
    experts(Path(td))
for key, value in sorted(maxima.items()):
    print(*key, f"{value:.9g}")
