"""Eager three-stream residuals for the local Mistral5 Nano checkpoint.

Checkpoint: dim=3072, num_residuals=3, norm_eps=1e-5, max_forget=0.1.
``w(suffix)`` returns the original-dtype tensor on the current device. For
``read``/``write`` the caller supplies the ``layers.N.`` prefix; ``final_read``
needs the global loader instead. Original checkpoint sublayer indices are
preserved, rather than vLLM's fused-block indices.

Integration, with s = initialize(embedding_bf16):

    shortcut = read(s, w, "shortcut_moe")  # MoE only; before attention writes
    attention_input = read(s, w, "attention")
    s = write(s, attention(attention_input), w, "attention")
    ffn_input = read(s, w, "ffn")          # dense/shared FFN after attention
    shared, routed = moe(ffn_input, shortcut)
    s = write(s, routed, w, "ffn", extra_update=shared)
    logits_input = final_read(s, global_w)  # once after all sublayers

Standalone attention/FFN sublayers only use their own branch. The caller
selects the appropriate original ``layers.N.`` loader for each sublayer.

This follows the numerical boundaries of wide_residual.py's fused kernel:
BF16 stream storage, read factors rounded to the stream dtype, FP32 read
accumulation, BF16 mix before RMSNorm, FP32 normalization and write arithmetic.
It does not reproduce Triton transcendental approximations or promise bitwise
agreement with its GPU kernels. No vLLM, Triton or device initialization occurs.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

WeightLoader = Callable[[str], torch.Tensor]
HIDDEN_SIZE = 3072
NUM_STREAMS = 3
NORM_EPS = 1e-5
MAX_FORGET = 0.1

__all__ = ["initialize", "read", "write", "final_read"]

_READ_KEYS = {
    "attention": ("attention_connection.reader.read_logit", "attention_norm.weight"),
    "ffn": ("ffn_connection.reader.read_logit", "ffn_norm.weight"),
    "shortcut_moe": ("shortcut_moe_reader.read_logit", "shortcut_moe_pre_norm.weight"),
}
_DTYPES = (torch.bfloat16, torch.float32)


def _hidden(value: torch.Tensor, name: str) -> None:
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 3
        or value.shape[-1] != HIDDEN_SIZE
        or value.dtype not in _DTYPES
    ):
        raise ValueError(f"{name} must be a BF16/FP32 tensor [batch,seq,{HIDDEN_SIZE}]")


def _streams(value: torch.Tensor) -> None:
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 4
        or value.shape[-2:] != (NUM_STREAMS, HIDDEN_SIZE)
        or value.dtype not in _DTYPES
    ):
        raise ValueError(f"streams must be BF16/FP32 [batch,seq,{NUM_STREAMS},{HIDDEN_SIZE}]")


def _weight(w: WeightLoader, suffix: str, size: int, device: torch.device) -> torch.Tensor:
    value = w(suffix)
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != (size,)
        or value.dtype not in _DTYPES
        or value.device != device
    ):
        raise ValueError(f"{suffix} must be BF16/FP32 [{size}] on {device}")
    return value


def _read_normed(
    streams: torch.Tensor,
    w: WeightLoader,
    read_key: str,
    norm_key: str,
    eps: float,
) -> torch.Tensor:
    _streams(streams)
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    logits = _weight(w, read_key, NUM_STREAMS, streams.device)
    norm_weight = _weight(w, norm_key, HIDDEN_SIZE, streams.device)
    factors = torch.sigmoid(logits.float()).to(streams.dtype).float()
    mixed = torch.zeros(streams.shape[:-2] + (HIDDEN_SIZE,), dtype=torch.float32, device=streams.device)
    # Keep the reference kernel's stream order instead of a matmul/reduction tree.
    for index in range(NUM_STREAMS):
        mixed = torch.addcmul(mixed, streams[..., index, :].float(), factors[index])
    # The kernel rounds the mixed vector to the norm weight's dtype first.
    normalized_input = mixed.to(norm_weight.dtype).float()
    variance = normalized_input.square().mean(dim=-1, keepdim=True)
    normalized = normalized_input * torch.rsqrt(variance + eps)
    return (normalized * norm_weight.float()).to(norm_weight.dtype)


def initialize(hidden: torch.Tensor) -> torch.Tensor:
    """Copy embedding rows into three independent streams, preserving dtype.

    Nano omits residual_in_fp32, whose reference default is False. BF16
    embeddings therefore produce BF16 stored streams; an explicit FP32 input
    retains FP32 storage. This function never aliases the caller's tensor.
    """
    _hidden(hidden, "hidden")
    return hidden.unsqueeze(-2).repeat(1, 1, NUM_STREAMS, 1)


def read(
    streams: torch.Tensor,
    w: WeightLoader,
    branch: str = "attention",
    *,
    eps: float = NORM_EPS,
) -> torch.Tensor:
    """Read and RMS-normalize attention, ffn, or shortcut_moe inputs.

    ``shortcut_moe`` reads the same pre-attention streams as attention. It
    is a read-only route with its own normalization, not another residual
    write. Output has the normalization weight's original dtype (BF16 in Nano).
    """
    if not isinstance(branch, str) or branch not in _READ_KEYS:
        raise ValueError("read branch must be attention, ffn, or shortcut_moe")
    return _read_normed(streams, w, *_READ_KEYS[branch], eps)


def write(
    streams: torch.Tensor,
    update: torch.Tensor,
    w: WeightLoader,
    branch: str = "attention",
    *,
    max_forget: float = MAX_FORGET,
    extra_update: torch.Tensor | None = None,
) -> torch.Tensor:
    """Write a sublayer result to all streams, returning fresh stored streams.

    s' = retention * s + write_factor * update, where write_factor is
    2*sigmoid(write_logit) and retention is
    1-max_forget*sigmoid(-retention_logit). Coefficients and arithmetic are
    FP32; the final result returns to streams.dtype. Optional shared/routed
    MoE updates are added in FP32 before the write, as in the fused kernel.
    """
    _streams(streams)
    if not isinstance(branch, str) or branch not in ("attention", "ffn"):
        raise ValueError("write branch must be attention or ffn")
    if (
        isinstance(max_forget, bool)
        or not isinstance(max_forget, (int, float))
        or not math.isfinite(max_forget)
        or not 0 <= max_forget <= 1
    ):
        raise ValueError("max_forget must be finite and between zero and one")
    _hidden(update, "update")
    shape = streams.shape[:2] + (HIDDEN_SIZE,)
    if update.shape != shape or update.device != streams.device:
        raise ValueError("update batch, sequence and device must match streams")
    update_fp32 = update.float()
    if extra_update is not None:
        _hidden(extra_update, "extra_update")
        if extra_update.shape != shape or extra_update.device != streams.device:
            raise ValueError("extra_update batch, sequence and device must match streams")
        update_fp32 = update_fp32 + extra_update.float()
    prefix = f"{branch}_connection.writer."
    write_logits = _weight(w, prefix + "write_logit", NUM_STREAMS, streams.device)
    retention_logits = _weight(w, prefix + "discount.retention_logit", NUM_STREAMS, streams.device)
    write_factor = (2 * torch.sigmoid(write_logits.float())).view(1, 1, NUM_STREAMS, 1)
    retention = (1 - max_forget * torch.sigmoid(-retention_logits.float())).view(1, 1, NUM_STREAMS, 1)
    base = streams.float() * retention
    return torch.addcmul(base, update_fp32.unsqueeze(-2), write_factor).to(streams.dtype)


def final_read(streams: torch.Tensor, w: WeightLoader, *, eps: float = NORM_EPS) -> torch.Tensor:
    """Global final read plus RMSNorm, before the output projection.

    Pass the global loader here, with no layers.N. prefix: the actual keys
    are wide_residual_readout.read_logit and norm.weight.
    """
    return _read_normed(streams, w, "wide_residual_readout.read_logit", "norm.weight", eps)
