"""Streaming differentiable Qwen3-8B reader. All GGUF storage stays on the host."""

from pathlib import Path
import torch
import torch.nn.functional as F

from amd_q2 import rotate
from qwen3_calibrate import norm
from qwen3_trellis import ROOT, gguf, levels

PROJS = ("gate", "up", "down")
BUILD = ROOT / "build"
TYPE = gguf.GGMLQuantizationType


def ffn_key(i, name):
    return f"blk.{i}.ffn_{name}.weight"


def decode_blocks(raw, table, reverse):
    """Expand little-endian pairs into 12-bit states, resetting at each block."""
    data = raw.reshape(-1, 18)
    pairs = reverse[data[:, 2:].int()]
    prior = F.pad(pairs, (2, 0))
    windows = (prior[:, :-2] << 16) | (prior[:, 1:-1] << 8) | pairs
    shifts = torch.tensor([6, 4, 2, 0], device=data.device, dtype=torch.int32)
    states = ((windows[..., None] >> shifts) & 4095).reshape(-1, 64)
    return table[states] * data[:, :2].contiguous().view(torch.float16).float()


def reverse_pairs(device):
    return torch.tensor(
        [sum(((x >> (2 * i)) & 3) << (6 - 2 * i) for i in range(4)) for x in range(256)],
        dtype=torch.int32,
        device=device,
    )


def linear(x, matrix, trellis):
    if trellis:
        x = rotate(x.reshape(-1, x.shape[-1])).reshape_as(x)
    return F.linear(x, matrix)


def mlp(x, matrices, kinds, gains=None, observe=None):
    def project(z, p):
        y = linear(z, matrices[p], kinds[p] == TYPE.TRELLIS2)
        if observe is not None:
            observe(p, z, y)
        return y if gains is None else y * gains[p]

    return project(F.silu(project(x, "gate")) * project(x, "up"), "down")


class Model:
    def __init__(self, path, device="cuda"):
        self.path = Path(path)
        self.reader = gguf.GGUFReader(self.path)
        self.tensors = {t.name: t for t in self.reader.tensors}
        self.device = device
        self.table = torch.from_numpy(levels()).to(device)
        self.reverse = reverse_pairs(device)
        fields = self.reader.fields
        expected = {
            "general.architecture": "qwen3",
            "qwen3.block_count": 36,
            "qwen3.embedding_length": 4096,
            "qwen3.feed_forward_length": 12288,
            "qwen3.attention.head_count": 32,
            "qwen3.attention.head_count_kv": 8,
            "qwen3.rope.freq_base": 1e6,
        }
        for key, value in expected.items():
            if fields[key].contents() != value:
                raise ValueError(f"Unsupported Qwen3-8B field: {key}")
        self.depth = 36

    def decode(self, raw, kind):
        if kind == TYPE.TRELLIS2:
            parts = []
            for start in range(0, len(raw), 1024):
                x = torch.from_numpy(raw[start : start + 1024].copy()).to(self.device)
                parts.append(decode_blocks(x, self.table, self.reverse).view(len(x), -1))
            return torch.cat(parts)
        x = torch.from_numpy(raw.copy()).to(self.device)
        if kind == TYPE.F32:
            return x
        if kind == TYPE.BF16:
            return x.view(torch.bfloat16).float()
        if kind in (TYPE.Q8_0, TYPE.Q4_0):
            b = x.reshape(-1, 34 if kind == TYPE.Q8_0 else 18)
            d = b[:, :2].contiguous().view(torch.float16).float()
            v = b[:, 2:]
            codes = (
                v.view(torch.int8)
                if kind == TYPE.Q8_0
                else torch.cat((v & 15, v >> 4), 1).to(torch.int8) - 8
            )
            return (d * codes).reshape(len(x), -1)
        raise ValueError(f"Unsupported tensor type {kind}")

    def weight(self, key, rows=slice(None)):
        t = self.tensors[key]
        return self.decode(t.data[rows], t.tensor_type)

    def embedding(self, ids):
        return self.weight("token_embd.weight", ids.reshape(-1)).view(*ids.shape, 4096)

    def attention(self, x, i):
        def w(name):
            return self.weight(f"blk.{i}.{name}.weight")

        z = norm(x, w("attn_norm"))
        batch, length, _ = x.shape

        def heads(name):
            return F.linear(z, w("attn_" + name)).view(batch, length, -1, 128).transpose(1, 2)

        theta = 1e6 ** (-torch.arange(0, 128, 2, device=x.device).float() / 128)
        angles = torch.outer(torch.arange(length, device=x.device), theta).repeat(1, 2)

        def rope(t):
            a, b = t.chunk(2, -1)
            return t * angles.cos() + torch.cat((-b, a), -1) * angles.sin()

        q = rope(norm(heads("q"), w("attn_q_norm")))
        k = rope(norm(heads("k"), w("attn_k_norm")))
        v = heads("v")
        mask = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)

        def attend(a, b, c):
            scores = a @ b.repeat_interleave(4, 1).transpose(-1, -2) / 128**0.5
            return scores.masked_fill(mask, -torch.inf).softmax(-1) @ c.repeat_interleave(4, 1)

        y = torch.cat([attend(*t) for t in zip(q.split(4), k.split(4), v.split(4))])
        residual = x + F.linear(y.transpose(1, 2).reshape_as(x), w("attn_output"))
        return residual, norm(residual, w("ffn_norm"))

    def ffn(self, i):
        keys = {p: ffn_key(i, p) for p in PROJS}
        return (
            {p: self.weight(k) for p, k in keys.items()},
            {p: self.tensors[k].tensor_type for p, k in keys.items()},
        )

    def layer(self, x, i, gains=None, observe=None):
        residual, z = self.attention(x, i)
        return residual + mlp(z, *self.ffn(i), gains, observe)

    def logits(self, x):
        x = norm(x, self.weight("output_norm.weight"))
        head = self.tensors["output.weight"]
        return torch.cat(
            [
                F.linear(x, self.weight(head.name, slice(j, j + 16384)))
                for j in range(0, len(head.data), 16384)
            ],
            -1,
        )

    @torch.no_grad()
    def forward(self, ids, gains=None, save=None):
        x = self.embedding(ids)
        for i in range(self.depth):
            if save is not None:
                save.append(x.cpu())
            x = self.layer(x, i, None if gains is None else gains[i])
        return x
