"""Full-vocabulary teacher KL with explicit per-layer recomputation."""

import numpy as np
import torch
import torch.nn.functional as F

from qwen3_calibrate import norm
from .model import Model, PROJS, ffn_key
from .artifact import export, scale_rows


def batches(ids, tokens=512):
    """Keep complete causal windows together and bound vocabulary-sized buffers."""
    width = max(1, tokens // ids.shape[1])
    for start in range(0, len(ids), width):
        yield slice(start, min(start + width, len(ids)))


def loss_and_seed(model, x, teacher=None, labels=None):
    """Differentiate the head without retaining a full FP32 head on the device."""
    if (teacher is None) == (labels is None):
        raise ValueError("Provide either teacher log probabilities or next tokens")
    with torch.no_grad():
        scores = model.logits(x)
    scores.requires_grad_()
    if teacher is not None:
        loss = (
            F.kl_div(scores.log_softmax(-1), teacher, log_target=True, reduction="sum")
            / scores[..., 0].numel()
        )
    else:
        loss = F.cross_entropy(scores.flatten(0, 1), labels.flatten(), reduction="sum")
    if not torch.isfinite(loss):
        raise FloatingPointError("Invalid training loss")
    (grad,) = torch.autograd.grad(loss, scores)
    seed = torch.zeros_like(x)
    for j in range(0, scores.shape[-1], 16384):
        part = slice(j, j + 16384)
        seed.add_(grad[..., part] @ model.weight("output.weight", part))
    x = x.detach().requires_grad_()
    (dx,) = torch.autograd.grad(norm(x, model.weight("output_norm.weight")), x, seed)
    return loss.item(), dx


def backward(model, saved, seed, gains=None, observe=None):
    """Vector-Jacobian products, with just one layer's graph live at a time."""
    for i in reversed(range(model.depth)):
        x = saved.pop().to(model.device).requires_grad_()
        params = gains[i] if gains is not None else None
        hook = None if observe is None else observe(i)
        y = model.layer(x, i, params, hook)
        y.backward(seed)
        seed = x.grad
        del x, y


@torch.no_grad()
def evaluate(student, ids, teacher):
    result = []
    for part in batches(ids):
        scores = student.logits(student.forward(ids[part]))
        target = teacher[part].to(student.device)
        kl = F.kl_div(scores.log_softmax(-1), target, log_target=True, reduction="none").sum(-1)
        if not torch.isfinite(kl).all():
            raise FloatingPointError("Invalid KL")
        result.extend(kl.mean(1).tolist())
    return result


def distill(teacher, student, train, dev, output, steps, lr):
    if steps < 1 or lr <= 0:
        raise ValueError("Expected positive optimizer settings")
    ids = np.concatenate((train, dev))
    print("Computing BF16 log probabilities", flush=True)
    target = torch.empty((*ids.shape, len(teacher.tensors["output.weight"].data)), device="cpu")
    for part in batches(ids):
        target[part].copy_(teacher.logits(teacher.forward(ids[part])).log_softmax(-1))
    gains = [
        {
            p: torch.ones(
                len(student.tensors[ffn_key(i, p)].data), device=student.device, requires_grad=True
            )
            for p in PROJS
        }
        for i in range(student.depth)
    ]
    parameters = [g for layer in gains for g in layer.values()]
    optimizer = torch.optim.Adam(parameters, lr=lr)
    history = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = 0.0
        for part in batches(train):
            saved = []
            fraction = len(train[part]) / len(train)
            x = student.forward(train[part], gains, saved)
            value, seed = loss_and_seed(student, x, target[part].to(student.device))
            backward(student, saved, seed * fraction, gains)
            loss += value * fraction
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for g in parameters:
                g.clamp_(0.8, 1.2)
        history.append(dict(kl=loss, grad_norm=grad_norm.item()))
        print("step", step, history[-1], flush=True)
    changes = {}
    for i, layer in enumerate(gains):
        for p, g in layer.items():
            t = student.tensors[ffn_key(i, p)]
            changes[t.name] = (
                t.tensor_type,
                scale_rows(t.data, t.tensor_type, g.detach().cpu().numpy()),
            )
    export(student, output, "trellis-kl", changes)
    # Compare the exact serialized weights, including FP16 scale rounding.
    before = evaluate(student, ids, target)
    after = evaluate(Model(output, student.device), ids, target)
    split = len(train)
    return dict(
        history=history,
        train_kl_before=before[:split],
        train_kl_after=after[:split],
        dev_kl_before=before[split:],
        dev_kl_after=after[split:],
    )
