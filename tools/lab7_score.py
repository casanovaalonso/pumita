"""Score the layer-7 routed mixture with activations and routing held fixed."""

import math

import torch

if __package__:
    from .amd_q2 import activation, rotate
else:
    from amd_q2 import activation, rotate


EXPERTS = 512


@torch.inference_mode()
def mix(dev, weights, device, *, packed):
    """Return the gate-weighted expert outputs in the original residual basis."""
    z, ids, g = dev
    if z.ndim != 2 or ids.ndim != 2 or g.shape != ids.shape or len(z) != len(ids):
        raise ValueError('Incompatible activation and routing shapes')
    if ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool:
        raise ValueError('Expected integer expert IDs')
    ids = ids.long().flatten()
    if ((ids < 0) | (ids >= EXPERTS)).any():
        raise ValueError('Expert ID outside layer-7 range')

    order = ids.argsort(stable=True)
    tokens = (order // g.size(1)).to(device)
    gates = g.flatten()[order].to(device)
    inputs = z.to(device)
    if packed:
        inputs = rotate(inputs)
    out = torch.zeros_like(inputs)
    offset = 0
    for expert, count in enumerate(torch.bincount(ids, minlength=EXPERTS).tolist()):
        if not count:
            continue
        rows = slice(offset, offset + count)
        w1, w2 = weights(expert)
        hidden = activation(inputs[tokens[rows]] @ w1.T)
        if packed:
            hidden = rotate(hidden)
        contribution = (hidden @ w2.T) * gates[rows, None]
        out.index_add_(0, tokens[rows], contribution)
        offset += count
    return out.cpu()


def _statistics(ref, pred):
    return ((pred - ref).square().sum().item(), ref.square().sum().item(),
            pred.square().sum().item(), (ref * pred).sum().item(), ref.numel())


def _readout(stats):
    error, ref, pred, dot, size = map(math.fsum, zip(*stats))
    return dict(relative_l2=math.sqrt(error / ref) if ref else (0.0 if not error else None),
                cosine=dot / (math.sqrt(ref) * math.sqrt(pred)) if ref and pred else
                (1.0 if not ref and not pred else None), mse=error / size)


def metrics(reference, candidate, docs):
    """Summarize global, document and domain errors over the same token rows."""
    if reference.ndim != 2 or reference.shape != candidate.shape or not reference.numel():
        raise ValueError('Expected equal, nonempty two-dimensional outputs')
    ref, pred = reference.double(), candidate.double()
    if not torch.isfinite(ref).all() or not torch.isfinite(pred).all():
        raise ValueError('Nonfinite expert output')

    by_doc, by_domain = {}, {}
    all_stats = []
    offset = 0
    for doc in docs:
        end = offset + len(doc['tokens'])
        if end == offset or end > len(ref) or doc['id'] in by_doc:
            raise ValueError('Invalid document coverage')
        stats = _statistics(ref[offset:end], pred[offset:end])
        by_doc[doc['id']] = _readout([stats])
        by_domain.setdefault(doc['domain'], []).append(stats)
        all_stats.append(stats)
        offset = end
    if offset != len(ref):
        raise ValueError('Document sizes do not cover the output rows')
    return dict(_readout(all_stats), per_doc=by_doc,
                per_domain={key: _readout(stats) for key, stats in by_domain.items()})
