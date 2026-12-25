"""Eager BF16 Mistral5 Nano GDP, with a fresh FP32 recurrent state per call.

Reference: mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3,
``vllm/models/mistral/mistral_large5/nvidia/gdp.py`` and its GDP recurrence tests.
The local release's headers have 24 heads, K=128, V=64, three Householder
updates, a four-tap causal convolution and BF16 projections without FP8 scales.

This implements the full-sequence mathematical recurrence with zero initial
convolution/recurrent state. It has no persistent decode cache, padding mask,
packed/ragged sequences, tensor parallelism or speculative-state machinery.
Each batch row is an independent unpadded sequence. q/k L2 normalization,
decay/beta, recurrence and gated RMS reductions use FP32. Projections,
post-convolution activations, recurrence readout and final output are BF16.
Independent eager GEMMs and reductions can round differently from the native
fused/chunked CUDA implementation; this is not a bit-parity claim.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F

WIDTH, HEADS, KEY, VALUE, HOUSEHOLDERS, CONV = 3072, 24, 128, 64, 3, 4
NORM_EPS, L2_EPS = 1e-5, 1e-6


def _weight(w, suffix, shape, x):
    value = w("attention." + suffix)
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(shape):
        raise ValueError(f"Invalid GDP weight shape for attention.{suffix}; expected {shape}")
    if value.device != x.device or not value.is_floating_point():
        raise ValueError(f"GDP weight attention.{suffix} must be floating point on {x.device}")
    return value


def _project(x, w, name, outputs):
    weight = _weight(w, name + ".weight", (outputs, x.shape[-1]), x)
    return F.linear(x, weight.to(dtype=x.dtype))


def _causal_conv(x, weight):
    """Four-tap depthwise causal convolution, then SiLU, with one BF16 store.

    The checkpoint's final tap multiplies the current token. FP32 convolution
    accumulation and activation avoid introducing a BF16 rounding point
    between convolution and SiLU that the native causal-conv kernel lacks.
    """
    channels, taps = weight.shape
    if x.ndim != 3 or x.shape[-1] != channels or taps < 1:
        raise ValueError("Invalid GDP causal convolution geometry")
    convolved = F.conv1d(
        x.float().transpose(1, 2), weight.float().unsqueeze(1), padding=taps - 1, groups=channels
    )[..., : x.shape[1]]
    return F.silu(convolved).transpose(1, 2).to(dtype=x.dtype)


def _recurrent(q, k, v, log_decay, beta):
    """Return (readouts, final_state) for [B,T,H,...] inputs of any head size.

    k/v have an extra Householder dimension after H. State is [B,H,V,K] FP32.
    Decay happens once per token, every update reads the state left by the
    previous update, and the query reads only after the final update.
    """
    batch, length, heads, key_width = q.shape
    if (
        k.ndim != 5
        or k.shape[:3] != q.shape[:3]
        or k.shape[-1] != key_width
        or v.ndim != 5
        or v.shape[:4] != k.shape[:4]
        or log_decay.shape != q.shape[:3]
        or beta.shape != k.shape[:4]
    ):
        raise ValueError("Invalid GDP recurrent input geometry")
    qf, kf = q.float(), k.float()
    qf = qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + L2_EPS)
    kf = kf * torch.rsqrt(kf.square().sum(-1, keepdim=True) + L2_EPS)
    vf, bf = v.float(), beta.float()
    state = torch.zeros((batch, heads, v.shape[-1], key_width), dtype=torch.float32, device=q.device)
    output = q.new_empty((batch, length, heads, v.shape[-1]))
    scale = key_width**-0.5
    for token in range(length):
        state.mul_(log_decay[:, token].float().exp()[..., None, None])
        for update in range(k.shape[3]):
            key = kf[:, token, :, update]
            prediction = (state * key.unsqueeze(-2)).sum(-1)
            residual = (vf[:, token, :, update] - prediction) * bf[:, token, :, update, None]
            state.add_(residual.unsqueeze(-1) * key.unsqueeze(-2))
        output[:, token] = ((state * qf[:, token].unsqueeze(-2)).sum(-1) * scale).to(q.dtype)
    return output, state


def _gated_norm(output, gate, weight, *, eps=NORM_EPS):
    """Mamba2 gate-before-RMSNorm, independently over each value head."""
    # Native RMSNormGated(norm_before_gate=False, group_size=64, activation=silu).
    gated = output.float() * F.silu(gate.reshape_as(output).float())
    normalized = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + eps)
    normalized = normalized * weight.float().reshape(output.shape[-2:])
    return normalized.flatten(-2).to(output.dtype)


@torch.inference_mode()
def gdp(x: torch.Tensor, w: Callable[[str], torch.Tensor]) -> torch.Tensor:
    """Return the BF16 GDP mixer output [B,T,3072], before its residual writer.

    ``x`` is the caller's already normalized BF16 attention input. ``w`` owns
    the physical ``layers.N.`` prefix and receives native suffixes such as
    ``attention.wq.weight``. Weight tensors must already be on ``x.device``.
    This function works on CPU and PyTorch ROCm without CUDA-specific kernels.
    """
    if x.ndim != 3 or x.shape[-1] != WIDTH or x.dtype != torch.bfloat16 or x.shape[0] < 1:
        raise ValueError("GDP expects BF16 input [batch,seq,3072] with batch >= 1")
    if x.shape[1] == 0:
        return x.clone()
    batch, length, _ = x.shape
    q = _project(x, w, "wq", HEADS * KEY)
    q = _causal_conv(q, _weight(w, "q_conv1d.weight", (HEADS * KEY, CONV), x))
    k = _project(x, w, "wk", HEADS * HOUSEHOLDERS * KEY)
    k = _causal_conv(k, _weight(w, "k_conv1d.weight", (HEADS * HOUSEHOLDERS * KEY, CONV), x))
    v = _project(x, w, "wv", HEADS * HOUSEHOLDERS * VALUE)
    v = _causal_conv(v, _weight(w, "v_conv1d.weight", (HEADS * HOUSEHOLDERS * VALUE, CONV), x))
    decay = _project(x, w, "w_decay", HEADS).float()
    a_log = _weight(w, "decay.A_log", (HEADS,), x).float()
    dt_bias = _weight(w, "decay.dt_bias", (HEADS,), x).float()
    # params.json: softplus decay, lower_bound=null; beta's sigmoid stays FP32.
    log_decay = -a_log.exp() * F.softplus(decay + dt_bias)
    beta = _project(x, w, "w_beta", HEADS * HOUSEHOLDERS).float().sigmoid()
    output, _state = _recurrent(
        q.reshape(batch, length, HEADS, KEY),
        k.reshape(batch, length, HEADS, HOUSEHOLDERS, KEY),
        v.reshape(batch, length, HEADS, HOUSEHOLDERS, VALUE),
        log_decay,
        beta.reshape(batch, length, HEADS, HOUSEHOLDERS),
    )
    gate = _project(x, w, "wo_gate", HEADS * VALUE)
    output = _gated_norm(output, gate, _weight(w, "o_norm.weight", (HEADS * VALUE,), x))
    return _project(output, w, "wo", WIDTH)
