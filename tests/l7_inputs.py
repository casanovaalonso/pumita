"""Build a fresh FP32 oracle for layer 7 with the pinned upstream CPU decoder."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
import torch.nn.functional as F

root = Path(__file__).resolve().parents[1]
out, lamq = map(Path, sys.argv[1:])
sys.path[:0] = [str(root/"tools"), str(lamq)]
import reference as ref

for i in range(int(os.environ.get("GIT_CONFIG_COUNT", "0"))):
    os.environ.setdefault(f"GIT_CONFIG_VALUE_{i}", "")
git = ["git", "-C", str(lamq)]
revision = "2de6663dd2d704337b6eecae820d210734825814"
if (subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, env=dict(os.environ)).strip() != revision or
        subprocess.check_output([*git, "status", "--porcelain", "--", "runtime_cuda", "runtime_mlx"],
                                env=dict(os.environ))):
    raise RuntimeError("Expected clean runtime_cuda and runtime_mlx at " + revision)
from runtime_cuda.mistral5 import arch, codecs

torch.set_num_threads(4)
data = root/"data/l7"
rate = "rtr2p25"
bank = data/"experts_layer_07.bin"
size = codecs.expert_bytes(rate=rate)
if size != 1779200 or codecs.periodic_k_seq(rate) != (2, 2, 2, 3):
    raise ValueError("Unexpected trellis")
index = json.loads((data/"index.json").read_text())
if (index["layer"], index["rate"], index["revision"], index["record_bytes"]) != (
        7, rate, "77a3aa6bf6e845567c03c86bc7cb4ae9aa500fee", size):
    raise ValueError("Wrong layer or revision")
pinned = json.loads((root/"tests/l7_hashes.json").read_text())
for name, expected in pinned.items():
    with (data/name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"{name} mismatched digest")
tables = torch.load(data/"codebooks.pt", map_location="cpu", weights_only=True)
for key in (rate, "lm8"):
    if (data/f"codebooks/{key}.f16.bin").read_bytes() != tables[key].numpy().tobytes():
        raise ValueError(f"Bad raw table {key}")


def load(name, shape, dtype=torch.bfloat16):
    return ref._bf16_file(data/("layers.7."+name), dtype, shape)


def shared(i, shape, seed):
    name = f"shared_experts.w{i}.weight."
    return codecs.decode_dense_matrix(dict(rate="lm8", shape=shape, seed=seed,
        codes=load(name+"codes", shape, torch.uint8),
        scales=load(name+"scales", [shape[0]], torch.float16)), table=tables["lm8"].float())


def save(path, tensor):
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Nonfinite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(tensor.contiguous().numpy().tobytes())


for dim, seed in [(768, 0), (4096, 0), (3072, 530987878), (4096, 1769518259)]:
    factors = codecs._fp32_rht_factors(dim, seed, torch.device("cpu"))
    for name, factor in zip(("A", "B", "signs"), factors, strict=True):
        save(out/"rotations"/f"{dim}_{seed}"/f"{name}.f32.bin", factor.float())

s1 = shared(1, [4096, 3072], 530987878)
s2 = shared(2, [3072, 4096], 1769518259)
gate = load("gate.weight", [512, 3072]).float()
bias = load("router_biases", [512], torch.float32)
down = load("routed_expert_down_proj.weight", [768, 3072]).float()
norm = load("routed_expert_norm.weight", [768])
up = load("routed_expert_up_proj.weight", [3072, 768]).float()
for name, case in ref.make_cases(s1).items():
    dest = out/"fp32"/name
    x, y = case["shortcut"], case["shared_input"]
    logits = F.linear(x, gate)
    ids, coef = arch.routing(logits, bias, 10, 3.16)
    ids, coef = ids.flatten(), coef.flatten()
    print(name, ids.tolist())
    z = F.linear(x, down)
    stages = []
    with bank.open("rb") as f:
        for i in ids.tolist():
            f.seek(i*size)
            raw = torch.frombuffer(bytearray(f.read(size)), dtype=torch.uint8).reshape(1, size)
            w1, w2 = codecs.decode_batch(raw, 768, 4096, rate, table=tables[rate].float())
            h = F.linear(z, w1[0])
            act = arch.clamped_relu2(h, 16., routed=True)
            stages.append((h, act, F.linear(act, w2[0])))
    first, activation, second = map(torch.stack, zip(*stages))
    mixture = (second * coef[:, None]).sum(0)
    normed = arch.rms_norm(mixture, norm, 1e-5)
    routed = F.linear(normed, up)
    h = F.linear(y, s1)
    act = arch.clamped_relu2(h, 16., routed=False)
    dense = F.linear(act, s2)
    for field, t in dict(shortcut=x, sharedInput=y, ids=ids.int(), coefficients=coef,
                         logits=logits, latent=z, w1=first, activation=activation, w2=second,
                         mixture=mixture, normed=normed, routed=routed, sharedW1=h,
                         sharedActivation=act, shared=dense, sum=routed+dense).items():
        save(dest/field, t)
