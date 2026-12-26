"""Eager text teacher. MXFP4 weights, BF16 projections, FP32 routing and reduction."""

import torch
import torch.nn.functional as F


def activate(x):
    return torch.relu((16 * torch.tanh(x.float() / 16)).to(x.dtype)).square()


def feed_forward(x, w, prefix):
    h = F.linear(x, w(prefix + ".w1.weight"))
    return F.linear(activate(h), w(prefix + ".w2.weight"))


def route(shortcut, w):
    # Score-space bias chooses the winners but is not part of their weights.
    logits = F.linear(shortcut.float(), w("gate.weight").float())
    scores = logits.sigmoid()
    keys = scores + w("router_biases")
    ids = keys.topk(10, dim=-1).indices
    raw = scores.gather(-1, ids)
    weights = raw / raw.sum(-1, keepdim=True) * 3.16
    latent = F.linear(shortcut, w("routed_expert_down_proj.weight"))
    return latent, ids, weights


def unpack(packed, scales, table):
    """E2M1 low nibble first and one UE8M0 scale per 32 values."""
    codes = torch.stack((packed & 15, packed >> 4), dim=-1)
    values = table.index_select(0, codes.flatten().int()).view(*scales.shape, 32)
    scale = torch.exp2(scales.float() - 127)
    return (values * scale.unsqueeze(-1)).flatten(-2).bfloat16()


def expert_sum(latent, ids, weights, load, group=8, *, spans=None, projection=None):
    """Visit each expert once. Tokens are unique within each expert's update."""
    flat = ids.flatten()
    order = flat.argsort(stable=True)
    # Preserve within-expert token order and GEMM geometry for each batch.
    # A global pool changes BF16 rounding on ROCm as other documents are added.
    if spans is None:
        spans = [slice(0, len(ids))]
    start = 0
    counts = []
    for span in spans:
        if span.start != start or not start < span.stop <= len(ids) or span.step is not None:
            raise ValueError("Invalid batch partition")
        counts.append(torch.bincount(ids[span].flatten(), minlength=512))
        start = span.stop
    if start != len(ids):
        raise ValueError("Incomplete batch partition")
    ends = torch.stack(counts, dim=1).flatten().cumsum(0).view(512, -1).tolist()
    offsets = [row[-1] for row in ends]
    rows = order // ids.shape[-1]
    factors = weights.flatten().index_select(0, order)
    result = torch.zeros_like(latent, dtype=torch.float32)
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=ids.device)
    table = torch.cat((table, -table))
    start = 0
    for first in range(0, 512, group):
        active = [
            i for i in range(first, min(512, first + group)) if offsets[i] > (offsets[i - 1] if i else 0)
        ]
        if not active:
            continue

        def original(key):
            def stack(suffix):
                return torch.stack([load(f"experts.{i}.{key}.{suffix}") for i in active]).to(ids.device)

            return unpack(stack("weight"), stack("weight_scale"), table)

        if projection is None:
            up, down = original("w1"), original("w2")
        else:
            up, down = projection(active, ids.device)
        for idx, expert in enumerate(active):
            for end in ends[expert]:
                # Bound temporary activations even for a very frequent expert.
                for lo in range(start, end, 4096):
                    hi = min(end, lo + 4096)
                    token = rows[lo:hi]
                    x = latent.index_select(0, token)
                    y = F.linear(activate(F.linear(x, up[idx])), down[idx])
                    update = result.index_select(0, token) + y.float() * factors[lo:hi, None]
                    result.index_copy_(0, token, update)
                start = end
        del up, down
    return result.bfloat16()


def project(y, w):
    normalized = F.rms_norm(y.float(), (768,), w("routed_expert_norm.weight").float(), eps=1e-5)
    return F.linear(normalized.bfloat16(), w("routed_expert_up_proj.weight"))
