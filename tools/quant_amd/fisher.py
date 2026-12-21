"""Empirical diagonal Fisher for sequence NLL and budgeted GGUF tensor selection."""

import math
import torch

from qwen3_joint import unrotate
from .artifact import export
from .finetune import backward, batches, loss_and_seed
from .model import ffn_key, PROJS, TYPE


def q4_blocks(w):
    """GGML Q4_0, including signed FP16 scale and low/high nibble order."""
    x = w.reshape(-1, 32)
    peak = x.gather(1, x.abs().argmax(1, keepdim=True))
    scale = peak / -8
    inv = torch.where(scale != 0, scale.reciprocal(), 0.0)
    codes = (x * inv + 8.5).clamp(0, 15).to(torch.uint8)
    packed = codes[:, :16] | (codes[:, 16:] << 4)
    return torch.cat((scale.half().view(torch.uint8), packed), 1).view(len(w), -1)


def distortion(x, dy, w, low, high):
    """Mean squared parameter gradients over sequences times squared weight errors."""
    fisher = torch.zeros_like(w)
    for a, b in zip(x, dy, strict=True):
        fisher.add_((b.T @ a).square())
    fisher.div_(len(x))
    return [(fisher * (w - v).square()).sum().item() for v in (low, high)]


def allocate(scores, budget, cost):
    """Equal-size Qwen3 FFN tensors make descending marginal utility exact."""
    if budget < 0 or cost <= 0 or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Invalid budget or Fisher score")
    ranked = sorted((k for k in scores if scores[k] > 0), key=lambda k: (-scores[k], k))
    return ranked[: budget // cost]


def mixed(teacher, student, ids, output, bpw):
    keys = [ffn_key(i, p) for i in range(student.depth) for p in PROJS]
    if not 2.25 <= bpw <= 4.5:
        raise ValueError("Target FFN rate must be in [2.25, 4.5]")
    sizes = {student.tensors[k].n_elements for k in keys}
    if len(sizes) != 1 or any(student.tensors[k].tensor_type != TYPE.TRELLIS2 for k in keys):
        raise ValueError("Expected equal-size Trellis2 matrices")
    weights = int(sizes.pop()) * len(keys)
    base = sum(int(student.tensors[k].n_bytes) for k in keys)
    cost = int(student.tensors[keys[0]].n_bytes)  # Q4_0 doubles the payload
    limit = math.floor(bpw * weights / 8)
    stats = {k: [0.0, 0.0] for k in keys}
    counts = dict.fromkeys(keys, 0)

    def observer(i):
        def observe(p, x, y):
            key = ffn_key(i, p)

            def record(grad):
                w = teacher.weight(key)
                low = unrotate(student.weight(key))
                high = student.decode(q4_blocks(w).cpu().numpy(), TYPE.Q4_0)
                values = distortion(x.detach(), grad, w, low, high)
                for j, v in enumerate(values):
                    stats[key][j] += v * (len(x) / len(ids))
                counts[key] += len(x)

            y.register_hook(record)

        return observe

    loss = 0.0
    for part in batches(ids):
        saved = []
        x = teacher.forward(ids[part, :-1], save=saved)
        labels = torch.tensor(ids[part, 1:], device=teacher.device, dtype=torch.long)
        value, seed = loss_and_seed(teacher, x, labels=labels)
        backward(teacher, saved, seed, observe=observer)
        loss += value
    if any(n != len(ids) for n in counts.values()):
        raise RuntimeError("Missing FFN gradients")
    scores = {k: a - b for k, (a, b) in stats.items()}
    picks = allocate(scores, limit - base, cost)
    if not picks:
        raise ValueError("No beneficial promotion fits the budget; keep the original file")
    changes = {k: (TYPE.Q4_0, q4_blocks(teacher.weight(k)).cpu().numpy()) for k in picks}
    export(student, output, "fisher-t2-q4", changes)
    payload = base + cost * len(picks)
    return dict(
        nll=loss / ids[:, 1:].size,
        selected=picks,
        distortion_t2_q4=stats,
        ffn_bytes=payload,
        ffn_limit=limit,
        ffn_bpw=payload * 8 / weights,
    )
