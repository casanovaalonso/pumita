"""Check GPU routing and every stage against independent T1 files."""
from pathlib import Path
import json
import argparse
import hashlib
import subprocess
import tempfile

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("exe")
parser.add_argument("device")
for arg in ("build", "ref", "data", "--export"):
    parser.add_argument(arg, type=Path)
args = parser.parse_args()
exe, device, build, ref, data = args.exe, args.device, args.build, args.ref, args.data
torch.set_num_threads(4)
cases = json.loads((ref / "index.json").read_text())["cases"]
maxima = {}
minima = {}
source = json.loads(Path(__file__).with_name("t5_inputs.json").read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_inputs():
    for folder, group in ((data, "data"), (ref, "factors")):
        for name, expected in source[group].items():
            if digest(folder / name) != expected:
                raise ValueError(f"{name}: does not match pinned {group}")
    verified = json.loads((ref / "verification.json").read_text())
    if verified["sources"]["revision"] != source["reference_revision"]:
        raise ValueError("Unexpected T1 revision")
    for name, expected in verified["files"].items():
        if digest(ref / name) != expected:
            raise ValueError(f"{name}: mismatched T1 reference")


def read(path, dtype=torch.float32):
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=dtype)


def check(case, stage, actual, expected, limit):
    if actual.shape != expected.shape:
        raise ValueError(f"{case}/{stage}: {actual.shape} != {expected.shape}")
    a, e = actual.double(), expected.double()
    norm = e.norm().item()
    err = ((a-e).norm()/norm if norm else (a-e).abs().max()).item()
    key = (case.split("/")[0], stage, "rel" if norm else "abs")
    maxima[key] = max(maxima.get(key, 0), err)
    if norm and a.norm() > 0:
        cos = torch.dot(a, e).item() / (a.norm().item()*norm)
        minima[key] = min(minima.get(key, 1), cos)
    if not torch.isfinite(a-e).all() or err > (limit if norm else 1e-6):
        torch.save(dict(case=case, stage=stage, actual=actual, expected=expected),
                   build / "first-block-failure.pt")
        raise AssertionError(f"{case}/{stage}: error {err}")


def verify(mode, case, path):
    key = f"{mode}/{case}"
    metadata = json.loads((path / "capture.json").read_text())
    if metadata["precision"] != mode:
        raise AssertionError(f"{key}: wrong precision")
    base = ref / key
    ids = read(path / "ids", torch.int32).tolist()
    expected_ids = cases[key]["stages"]["routed/ids"]
    scores = read(base / "routed/logits").sigmoid()
    ranking = scores + read(data / "layers.5.router_biases")
    sorted_scores = ranking.sort(descending=True).values
    margin = (sorted_scores[9] - sorted_scores[10]).item()
    print(key, "margin", metadata["margin"], "T1", margin, "IDs", ids, flush=True)
    if ids != expected_ids or not abs(metadata["margin"] - margin) <= 1e-5:
        raise AssertionError(f"{key}: expected IDs {expected_ids}, margin {margin}")
    g = read(path / "g")
    if len(g) != 10 or (g < 0).any() or not abs(g.sum().item() - 3.16) <= 1e-5:
        raise AssertionError(f"{key}: invalid coefficients")
    check(key, "g", g, read(base / "routed/coefficients"), 1e-5)
    check(key, "logits", read(path / "logits"), read(base / "routed/logits"), 1e-4)
    dtype = torch.float32 if mode == "fp32" else torch.bfloat16
    for field in ("shortcut", "shared_input"):
        expected = read(base / "inputs" / field, dtype).float()
        if not torch.equal(read(path / field, torch.int32), expected.view(torch.int32)):
            raise AssertionError(f"{key}: incorrect source vector {field}")
    limit = 1e-3 if mode == "fp32" else 0.03
    check(key, "z", read(path / "z"), read(base / "routed/latent", dtype), limit)
    for name in ("w1", "activation", "w2"):
        actual = read(path / name).reshape(10, -1)
        for pos, eid in enumerate(ids):
            expected = read(base / f"routed/experts/{pos:02d}_{eid}" / name, dtype)
            check(key, name, actual[pos], expected, limit)
    for name, stage in [("mixture","routed/mixture"), ("normed","routed/normed"),
                         ("routed","routed/output"), ("sharedW1","shared/w1"),
                         ("sharedActivation","shared/activation"), ("shared","shared/output"),
                         ("sum","sum")]:
        expected = read(base / stage, torch.float32 if name == "sum" else dtype)
        check(key, name, read(path / name), expected, limit)
    if not torch.equal(read(path / "sum"), read(path / "shared") + read(path / "routed")):
        raise AssertionError(f"{key}: FP32 sum mismatch")
    if mode == "bf16":
        for field in ("z", "w1", "activation", "w2", "mixture", "normed", "routed",
                      "sharedW1", "sharedActivation", "shared"):
            if (read(path / field, torch.int32) & 65535).any():
                raise AssertionError(f"{key}/{field}: missing BF16 rounding")
    # Test the rounding boundaries independently of GEMV error.
    h = read(path / "sharedW1")
    act = (16 * torch.tanh(h / 16)).relu().square().to(dtype).float()
    mix = read(path / "mixture")
    norm = read(data / "layers.5.routed_expert_norm.weight", torch.bfloat16).float()
    normalized = (mix * torch.rsqrt(mix.square().mean() + 1e-5) * norm).to(dtype).float()
    local_limit = 1e-3 if mode == "bf16" else 1e-5
    check(key, "dense_activation_isolated", read(path / "sharedActivation"), act, local_limit)
    check(key, "rms_isolated", read(path / "normed"), normalized, local_limit)
    shapes = dict(ids=[1,10], g=[1,10], z=[1,768], logits=[1,512],
                  w1=[1,10,4096], activation=[1,10,4096], w2=[1,10,768],
                  mixture=[1,768], normed=[1,768], sharedW1=[1,4096],
                  sharedActivation=[1,4096])
    for field in ("shortcut", "shared_input", "routed", "shared", "sum"):
        shapes[field] = [1,3072]
    metadata.update({k: source[k] for k in ("model", "layer", "revision", "reference_revision")})
    metadata.update(origin="synthetic", partition="T1", document=case, position=0,
                    prefix_model=None, seed=int(case[4:]) if case.startswith("seed") else None,
                    order="router", storage="float32-le", ids_storage="uint32-le",
                    rotation_seeds=dict(w1=0, w2=0, sharedW1=4189132692, sharedW2=970585288),
                    shapes=shapes, sha256={k: digest(path / k) for k in shapes})
    (path / "trace.json").write_text(json.dumps(metadata, indent=2))


verify_inputs()
if args.export and args.export.exists():
    raise FileExistsError(args.export)
with tempfile.TemporaryDirectory(dir=args.export.parent if args.export else None) as tmp:
    batch = Path(tmp) / "traces"
    batch.mkdir()
    for mode in ("fp32", "bf16"):
        dest = batch / mode
        subprocess.run([exe, device, build, ref, data, dest, mode], check=True, timeout=180)
        for case in ("seed42", "seed43", "seed44", "zeros", "impulse", "saturation"):
            verify(mode, case, dest / case)
    if args.export:
        (batch / "sources.json").write_text(json.dumps(source, indent=2))
        batch.rename(args.export)
for key in sorted(maxima):
    print(*key, f"max={maxima[key]:.9g}", f"minCos={minima.get(key, 'undefined')}")
