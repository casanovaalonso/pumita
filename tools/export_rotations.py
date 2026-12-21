"""Export contiguous little-endian FP32 RHT factors from codecs._fp32_rht_factors. Index by dimension and seed. A includes 1/sqrt(n). Check impulse and random inputs against codecs.rotate after reloading the files."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

ROTATIONS = [
    # (usage, dimension, seed)
    ("expert_w1", 768, 0),
    ("expert_w2", 4096, 0),
    ("shared_w1", 3072, 4189132692),
    ("shared_w2", 4096, 970585288),
]


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _write_f32(path, tensor):
    t = tensor.detach().to(torch.float32).contiguous()
    data = t.numpy().astype("<f4", copy=False).tobytes(order="C")
    path.write_bytes(data)
    return {"file": path.name, "shape": list(t.shape), "dtype": "F32",
            "bytes": len(data), "sha256": _sha256_bytes(data),
            "byte_order": "little", "file_offsets": [0, len(data)]}


def _read_f32(path, shape):
    raw = path.read_bytes()
    import numpy as np
    return torch.from_numpy(np.frombuffer(raw, dtype="<f4").astype("=f4", copy=True)).reshape(shape)


def _rotate_reconstructed(x, a, b, signs):
    """Apply signs, reshape by row and multiply by A on the left and B transpose on the right."""
    z = (x.float() * signs).reshape(-1, len(a), len(b))
    return (a @ z @ b.T).reshape_as(x)


def export_rotations(lamq_root, out, verify=True):
    sys.path.insert(0, str(lamq_root))
    from runtime_cuda.mistral5 import codecs
    root = Path(out) / "rotations"
    root.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(
        ["git", "-C", str(lamq_root), "rev-parse", "HEAD"], text=True, env=dict(os.environ)).strip()
    index = {"index_version": 1, "source_revision": revision,
             "source_module": "runtime_cuda/mistral5/codecs.py",
             "python_version": platform.python_version(),
             "torch_version": str(torch.__version__), "byte_order": "little",
             "entries": []}
    for use, n, seed in ROTATIONS:
        a, b, signs = codecs._fp32_rht_factors(n, seed, torch.device("cpu"))
        d = root / f"{n}_{seed}"
        d.mkdir(parents=True, exist_ok=True)
        entry = {"use": use, "dim": n, "seed": seed, "dir": d.name,
                 "A": _write_f32(d / "A.f32.bin", a),
                 "B": _write_f32(d / "B.f32.bin", b),
                 "signs": _write_f32(d / "signs.f32.bin", signs)}
        if verify:
            a2 = _read_f32(d / "A.f32.bin", entry["A"]["shape"])
            b2 = _read_f32(d / "B.f32.bin", entry["B"]["shape"])
            s2 = _read_f32(d / "signs.f32.bin", entry["signs"]["shape"])
            for key in ("A", "B", "signs"):
                raw = (d / entry[key]["file"]).read_bytes()
                if len(raw) != entry[key]["bytes"] or _sha256_bytes(raw) != entry[key]["sha256"]:
                    raise ValueError(f"{n}/{seed}/{key}: incorrect size or digest")
            assert torch.equal(a2, a) and torch.equal(b2, b) and torch.equal(s2, signs)
            torch.manual_seed(1234)
            impulse = torch.zeros(n); impulse[0] = 1.0
            rand = torch.randn(n)
            for x in (impulse, rand):
                expected = codecs.rotate(x, seed=seed)
                got = _rotate_reconstructed(x, a2, b2, s2)
                err = ((got - expected).norm() / expected.norm()).item()
                entry.setdefault("verification", []).append(
                    {"kind": "impulse" if x is impulse else "random",
                     "relative_l2": err})
                if not err < 1e-5:
                    raise AssertionError(f"rotation {n}/{seed}: error {err}")
        index["entries"].append(entry)
    # Each 4096 pair must retain its own signs.
    s0 = _read_f32(root / "4096_0" / "signs.f32.bin", [4096])
    s1 = _read_f32(root / "4096_970585288" / "signs.f32.bin", [4096])
    index["signs_4096_distinct"] = bool(not torch.equal(s0, s1))
    assert index["signs_4096_distinct"]
    (root / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lamq", default=os.environ.get(
        "LAMQ_AUDIT", os.path.join(os.path.expandvars("%TEMP%"), "lamq-audit")))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    idx = export_rotations(args.lamq, args.out)
    for e in idx["entries"]:
        print(e["use"], e["dim"], e["seed"], e["verification"])
