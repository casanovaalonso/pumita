"""Granite layer-zero down-only probe. No training or final evaluation data."""
import argparse
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
import transformers
from tokenizers import Tokenizer
from transformers import GraniteMoeForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
from evaluation.manifest import file_digest, write_once
from qwen3_trellis import init_device, levels
from trellis import Config, bind, decode, inverse, invoke

TEXTS = (
    "The capital of France is Paris. The river that crosses the city is the Seine.",
    "Para sumar dos fracciones con distinto denominador necesitamos calcular un denominador común.",
    "def squared_distance(a, b):\n    return sum((x-y)**2 for x, y in zip(a, b))",
    "Water expands when it freezes. This is why a block of ice floats in a glass of water.",
)
SHARDS = ("6933b6375074dc6cc4c0b98c9e126cd5fc899ef0cd80db0a932a232c6393c9cd",
          "271870f88e36f28ca87e86e11fa971b0b3e268fb9ac4495d42c66fdd1bc9d060")


def encode_down(device, weights):
    if weights.shape != (1024, 512) or weights.dtype != np.float32 or not np.isfinite(weights).all():
        raise ValueError("Invalid Granite down projection")
    # Arena word offsets. LUT occupies 4096 words, then source and transformed rows.
    x = np.ascontiguousarray(weights)
    n = x.size // 64
    device.up[:x.nbytes] = memoryview(x).cast("B")
    device.send(4096, x.nbytes)
    device.run("engine_h64", 8, 1024, 4096, 4096+x.size, 512)
    device.run("trellis_encode", n//64, 1, 4096+x.size, 4096, 0, n, 0)
    raw = device.read(4096, 5*n, "<u4").view("u1").reshape(n, 20)
    return np.concatenate((raw[:, :2], raw[:, 4:]), axis=1)


def roundtrip(w, dll_path, gpu):
    table = levels()
    if sha256(table.tobytes()).hexdigest() != "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f":
        raise ValueError("Unrecognized table")
    dll = bind(dll_path)
    config = Config(c.sizeof(Config), 1, table.ctypes.data, table.size, 8 << 20)
    ctx = c.c_void_p()
    if dll.qa_create(c.byref(config), c.byref(ctx)):
        raise RuntimeError("qa_create failed")
    result = np.empty_like(w)
    payload = sha256()
    size = worst = 0
    try:
        device = init_device(gpu)
        try:
            vk_hash = file_digest(Path(device.lib._name))
            for i, expert in enumerate(w):
                packed = encode_down(device, expert)
                payload.update(packed)
                size += packed.nbytes
                invoke(dll, ctx, 4, 1024, 512, packed, result[i])
                ref = inverse(decode(packed, table.astype("f8"))[2].reshape(1024, 512))
                np.testing.assert_allclose(result[i], ref, rtol=2e-6, atol=1e-7, equal_nan=False)
                worst = max(worst, float(np.max(np.abs(result[i]-ref))))
        finally:
            device.close()
    finally:
        dll.qa_destroy(ctx)
    if size != w.size//64*18:
        raise ValueError("Incorrect payload size")
    return result, dict(payload_sha256=payload.hexdigest(), payload_bytes=size, bf16_bytes=w.size*2,
                        vulkan_dll_sha256=vk_hash, gpu_selector=gpu,
                        max_abs_cpu_vs_numpy=worst,
                        weight_relative_l2=float(np.linalg.norm(result-w)/np.linalg.norm(w)))


@torch.inference_mode()
def measure(model, ids, moe, w, q):
    capture = {}
    def routing(module, args, output):
        capture["idx"], capture["gates"] = output[1:3]
        capture["experts"] = output[-1].topk(8, dim=-1).indices.flatten()[output[0]]

    def down(module, args):
        capture["hidden"], capture["counts"] = args

    hooks = [moe.router.register_forward_hook(routing), moe.output_linear.register_forward_pre_hook(down)]
    try:
        ref = model(ids, use_cache=False).logits[0].double()
    finally:
        for hook in hooks:
            hook.remove()
    original = moe.output_linear.weight
    try:
        moe.output_linear.weight = torch.nn.Parameter(torch.from_numpy(q).to(original.dtype), requires_grad=False)
        trial = model(ids, use_cache=False).logits[0].double()
    finally:
        moe.output_linear.weight = original
    # Fixed routes and unrounded reconstruction for the separate local diagnostic.
    counts = [int(n) for n in capture["counts"]]
    h = capture["hidden"].double().numpy()
    idx = capture["idx"].numpy()
    gates = capture["gates"].double().numpy()
    if (len(counts) != 32 or sum(counts) != ids.numel()*8
            or not np.array_equal(np.bincount(idx, minlength=ids.numel()), np.full(ids.numel(), 8))
            or not np.array_equal(capture["experts"].numpy(), np.repeat(np.arange(32), counts))):
        raise ValueError("Invalid expert assignments")
    mix = np.zeros((ids.numel(), 1024))
    separate = 0.
    start = 0
    for i, count in enumerate(counts):
        if count:
            sl = slice(start, start+count)
            err = (h[sl] @ (q[i].astype("f8")-w[i]).T)*gates[sl, None]
            separate += float(np.sum(err**2))
            np.add.at(mix, idx[sl], err)
            start += count
    logp, logq = ref.log_softmax(-1), trial.log_softmax(-1)
    kl = (logp.exp()*(logp-logq)).sum(-1)
    if not torch.isfinite(kl).all() or kl.min() < -1e-10 or not separate > 0:
        raise ValueError("Invalid metrics")
    return dict(tokens=ids.numel(), experts_active=sum(n>0 for n in counts),
                kl_sum=kl.sum().item(), top1_changes=int((ref.argmax(-1)!=trial.argmax(-1)).sum()),
                joint_energy=float(np.sum(mix**2)), separate_energy=separate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", default="auto")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if tuple(map(file_digest, sorted(args.model.glob("*.safetensors")))) != SHARDS:
        raise ValueError("Wrong Granite checkpoint")
    torch.set_num_threads(6)
    tokenizer = Tokenizer.from_file(str(args.model/"tokenizer.json"))
    model = GraniteMoeForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="eager").eval()
    moe = model.model.layers[0].block_sparse_moe
    w = moe.output_linear.weight.detach().float().numpy()
    if w.shape != (32, 1024, 512):
        raise ValueError("Unexpected expert layout")
    q, report = roundtrip(w, args.dll, args.gpu)
    rows = [measure(model, torch.tensor([tokenizer.encode(t, add_special_tokens=False).ids]), moe, w, q)
            for t in TEXTS]
    report.update(scope="granite-3.1-1b-base-layer0-down-smoke", rows=rows,
                  torch=torch.__version__, transformers=transformers.__version__,
                  tokenizer_sha256=file_digest(args.model/"tokenizer.json"),
                  cross_fraction=sum(r["joint_energy"] for r in rows)/sum(r["separate_energy"] for r in rows)-1,
                  kl_mean=sum(r["kl_sum"] for r in rows)/sum(r["tokens"] for r in rows),
                  cpu_dll_sha256=file_digest(args.dll), script_sha256=file_digest(Path(__file__)))
    print(json.dumps(report, indent=2))
    print(write_once(args.out, report))


if __name__ == "__main__":
    main()
