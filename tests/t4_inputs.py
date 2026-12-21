"""Generate and validate the T1 corpus for CTest, offline, once per build."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "tools"))
import reference
import export_rotations

out, lamq = map(Path, sys.argv[1:])
data = root / "data/l5"
revision = "2de6663dd2d704337b6eecae820d210734825814"
git = ["git", "-C", str(lamq)]
# CTest on Windows drops empty environment values. Restore empty Git
# options without replacing any supplied keys or values.
if os.name == "nt":
    for i in range(int(os.environ.get("GIT_CONFIG_COUNT", "0"))):
        os.environ.setdefault(f"GIT_CONFIG_VALUE_{i}", "")
if (subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, env=dict(os.environ)).strip() != revision
        or subprocess.check_output([*git, "status", "--porcelain", "--", "runtime_cuda"], env=dict(os.environ))):
    raise RuntimeError(f"Expected clean runtime_cuda at {revision}")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(folder):
    return {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p != folder / "verification.json"}


# The bank and raw RTR2 table are checked by the codec_inputs fixture.
legacy = json.loads((data / "index.json").read_text())
hashes = {t["name"]: t["sha256"] for t in legacy["tensors"]}
pins = json.loads(Path(__file__).with_name("t5_inputs.json").read_bytes())["data"]
sources = {"revision": revision, "torch": str(torch.__version__)}
for file in ("gate.weight", "router_biases", "routed_expert_down_proj.weight",
             "routed_expert_norm.weight", "routed_expert_up_proj.weight",
             "shared_experts.w1.weight.codes", "shared_experts.w1.weight.scales",
             "shared_experts.w2.weight.codes", "shared_experts.w2.weight.scales"):
    name = "layers.5." + file
    sources[name] = digest(data / name)
    if sources[name] != hashes[name] or sources[name] != pins[name]:
        raise ValueError(f"{name}: mismatch with T1 index or independent tensor pins")
if digest(data / "codebooks.pt") != "a9bc79e78e4ecbb828de43b67a2a8162ad11d1b573621d2c5ddc056cfdd1372f":
    raise ValueError("Unexpected codebooks.pt")
for name in ("reference.py", "export_rotations.py"):
    sources[name] = digest(root / "tools" / name)

if not out.exists():
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / "corpus"
        export_rotations.export_rotations(lamq, staging)
        index = reference.generate(data, lamq, staging)
        files = inventory(staging)
        reference._validate_cases(staging, index, files)
        (staging / "verification.json").write_text(json.dumps({"sources": sources, "files": files}))
        staging.rename(out)

verified = json.loads((out / "verification.json").read_text())
if sources != verified["sources"] or inventory(out) != verified["files"]:
    raise RuntimeError(f"Stale or damaged T1 cache in {out}. Configure a fresh build directory.")
print(f"Verified T1 inputs and {len(verified['files'])} generated files at {out}")
