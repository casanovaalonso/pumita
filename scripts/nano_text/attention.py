"""Mistral5 Nano short-window, NoPE sparse-MQA inference reference.

Checkpoint contract (params.json and layers.12 safetensors headers): hidden 3072,
16 query heads, one shared K/V head, head dimension 256, DSA top-k 2048.
For an independent unpadded window of at most 2048 tokens, every causal key is
selected: the DSA indexer and its layer sharing cannot prune any key. We therefore
compute dense causal MQA without reading the indexer weights. Positions restart
at zero; no rotary transform, cache, padding, norm, residual or wide-residual
connection is applied here. The caller supplies already normalized BF16 inputs.

Approximation: original BF16 projection weights are used directly; qscale_weight
is metadata for runtime requantization, NOT a multiplier for these BF16 weights.
Runtime FP8/MXFP8 projection/activation and FP8 KV-cache quantization are omitted.
QK, softmax and PV use FP32 eager reductions, unlike the fused tiled kernels
(which also round intermediate probabilities). This is not a bit-exact replica of
the upstream quantized NVIDIA runtime. Projection/output activations are BF16;
the caller owns residual state. No persistent or incremental state is kept.
"""

import torch
import torch.nn.functional as F

HIDDEN_SIZE = 3072
NUM_HEADS = 16
HEAD_DIM = 256
TOPK = 2048
MAX_WINDOW = TOPK


def _project(x, w, name, shape):
    weight = w(name)
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != shape:
        raise ValueError(f"Expected {name} with shape {shape}")
    if weight.device != x.device or weight.dtype != torch.bfloat16:
        raise ValueError(f"Expected {name} as original BF16 on {x.device}")
    return F.linear(x, weight)


@torch.inference_mode()
def attention(x, w):
    """Return pre-residual BF16 [batch,seq,3072] for BF16 x of that shape.

    w(suffix) returns an original tensor on x.device; the caller adds layers.N.
    Only attention.{wq,wk,wv,wo}.weight are requested. Windows are independent,
    unpadded and complete (no prefix KV cache); seq must be in [1,2048].
    """
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 3
        or x.dtype != torch.bfloat16
        or x.shape[0] < 1
        or not 1 <= x.shape[1] <= MAX_WINDOW
        or x.shape[2] != HIDDEN_SIZE
    ):
        raise ValueError("Expected unpadded BF16 [batch,seq<=2048,3072] input")
    batch, length, _ = x.shape
    query = _project(x, w, "attention.wq.weight", (NUM_HEADS * HEAD_DIM, HIDDEN_SIZE))
    key = _project(x, w, "attention.wk.weight", (HEAD_DIM, HIDDEN_SIZE))
    value = _project(x, w, "attention.wv.weight", (HEAD_DIM, HIDDEN_SIZE))
    query = query.reshape(batch, length, NUM_HEADS, HEAD_DIM).transpose(1, 2).float()
    key = key.unsqueeze(1).float()
    value = value.unsqueeze(1).float()
    scores = torch.matmul(query, key.transpose(-1, -2)) * (HEAD_DIM**-0.5)
    future = torch.ones((length, length), dtype=torch.bool, device=x.device).triu(1)
    scores.masked_fill_(future, -torch.inf)
    probability = torch.softmax(scores, dim=-1)
    context = torch.matmul(probability, value)
    context = context.transpose(1, 2).reshape(batch, length, NUM_HEADS * HEAD_DIM).to(torch.bfloat16)
    return _project(context, w, "attention.wo.weight", (HIDDEN_SIZE, NUM_HEADS * HEAD_DIM))
