"""Single-window Qwen3-8B reference. All forward weights come from safetensors."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from quant_amd.model import Model, TYPE

VOCAB = 151936
INDEX = "model.safetensors.index.json"


def mapping():
    names = {"token_embd.weight": "model.embed_tokens.weight",
             "output.weight": "lm_head.weight", "output_norm.weight": "model.norm.weight"}
    layer = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
             "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm",
             "attn_k_norm": "self_attn.k_norm"}
    layer.update({f"attn_{p}": f"self_attn.{p}_proj" for p in ("q", "k", "v")})
    layer.update({f"ffn_{p}": f"mlp.{p}_proj" for p in ("gate", "up", "down")})
    for i in range(36):
        for key, name in layer.items():
            names[f"blk.{i}.{key}.weight"] = f"model.layers.{i}.{name}.weight"
    return names


class SourceWeights:
    def __init__(self, root, index):
        self.root = root
        self.index = index
        self.names = mapping()

    def shape(self, key):
        name = self.names[key]
        with safe_open(self.root / self.index[name], framework="pt", device="cpu") as f:
            return tuple(f.get_slice(name).get_shape())

    def read(self, key, rows=slice(None), device="cpu"):
        name = self.names[key]
        with safe_open(self.root / self.index[name], framework="pt", device="cpu") as f:
            w = f.get_tensor(name)
            if w.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 source for {name}")
            return w[rows].to(device).float()


class SourceModel(Model):
    """Reuse attention, FFN, RMSNorm and chunked head, overriding all weight reads."""

    def __init__(self, source, gguf, device):
        super().__init__(gguf, device="cpu")
        self.source = source
        self.device = device
        if set(self.tensors) != set(source.names) or set(source.index) != set(source.names.values()):
            raise ValueError("Unexpected Qwen3 tensor mapping")
        if self.tensors["output.weight"].data.shape[0] != VOCAB:
            raise ValueError("Unexpected vocabulary size")

    def weight(self, key, rows=slice(None)):
        return self.source.read(key, rows, self.device)

    def embedding(self, ids):
        return self.weight("token_embd.weight", ids.flatten().tolist()).view(*ids.shape, 4096)


def compare(source, tensors):
    """Compare first, middle and last matrix rows, plus full normalization vectors."""
    summary = dict(tensors=len(tensors), elements=0, different=0, max_abs=0., worst_tensor=None)
    for key, t in tensors.items():
        if t.tensor_type not in (TYPE.BF16, TYPE.F32):
            raise ValueError(f"Unsupported conversion for {key}")
        # GGUFReader exposes BF16 as bytes along the last axis.
        logical = t.data.view("<u2") if t.tensor_type == TYPE.BF16 else t.data
        if logical.shape != source.shape(key):
            raise ValueError(f"Shape mismatch for {key}")
        n = len(t.data)
        rows = sorted({0, n // 2, n - 1}) if t.data.ndim == 2 else slice(None)
        actual = torch.from_numpy(t.data[rows].copy())
        if t.tensor_type == TYPE.BF16:
            actual = actual.view(torch.bfloat16).float()
        expected = source.read(key, rows)
        if actual.shape != expected.shape:
            raise ValueError(f"Shape mismatch for {key}")
        diff = (actual - expected).abs()
        if not torch.isfinite(diff).all():
            raise ValueError(f"Nonfinite sample for {key}")
        summary["elements"] += diff.numel()
        summary["different"] += diff.count_nonzero().item()
        if diff.max().item() > summary["max_abs"]:
            summary.update(max_abs=diff.max().item(), worst_tensor=key)
    return summary


def read_tokens(path):
    if path.stat().st_size != 256 * 4:
        raise ValueError("Expected 256 little-endian int32 token IDs")
    ids = np.fromfile(path, dtype="<i4")
    if ids.min() < 0 or ids.max() >= VOCAB:
        raise ValueError("Token outside Qwen3 vocabulary")
    return ids


def window(hidden):
    return hidden[:, 128:255]


def write_logits(path, logits, vocab):
    if logits.dtype != torch.float32 or logits.shape != (1, 127, vocab) or not torch.isfinite(logits).all():
        raise ValueError("Invalid source logits")
    with path.open("xb") as f:
        logits.cpu().numpy().astype("<f4", copy=False).tofile(f)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "gguf", "tokens", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    ids = torch.from_numpy(read_tokens(args.tokens)).long().unsqueeze(0)
    config = json.loads((args.source / "config.json").read_bytes())
    expected = dict(model_type="qwen3", num_hidden_layers=36, hidden_size=4096,
                    intermediate_size=12288, head_dim=128, num_attention_heads=32,
                    num_key_value_heads=8, rms_norm_eps=1e-6, rope_theta=1e6,
                    vocab_size=VOCAB, hidden_act="silu", rope_scaling=None)
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible source architecture")
    index = json.loads((args.source / INDEX).read_bytes())["weight_map"]
    source = SourceWeights(args.source, index)
    model = SourceModel(source, args.gguf, torch.device(args.device))
    sample = compare(source, model.tensors)
    files = sorted({"config.json", INDEX, *index.values()})
    hashes = {name: sha(args.source / name) for name in files}
    gguf_hash = sha(args.gguf)
    torch.set_float32_matmul_precision("highest")
    logits = model.logits(window(model.forward(ids)))
    write_logits(args.out, logits, VOCAB)
    print(json.dumps(dict(source_sha256=hashes, gguf_sha256=gguf_hash,
                          tokens_sha256=sha(args.tokens), logits_sha256=sha(args.out),
                          device=str(model.device), precision="BF16 weights, FP32 compute and logits",
                          weight_sample=sample, rows=127, vocab=VOCAB), allow_nan=False))


if __name__ == "__main__":
    main()
