"""M03 predictive score rows in one causal batch per development shard."""
import hashlib

import numpy as np
import torch

from amd_q2 import rotate
from .finetune import backward, loss_and_seed
from .model import PROJS
from .sensitivity import Draw, Fragment, GradientBank, _checksum, _manifest


def _observer(units, captures):
    def layer(i):
        local = [u for u in units if u.layer == i]
        if not local:
            return None

        def observe(projection, x, y):
            batch, length, width = x.shape
            blocks = [getattr(u, projection) for u in local]
            if width % 64 or any(b.row >= y.size(-1) or b.block >= width//64 for b in blocks):
                raise ValueError("Block outside matrix")
            # H64 interleaves input columns. Retain only selected blocks in the hook.
            z = rotate(x.detach().reshape(-1, width)).reshape(batch, length, -1, 64)
            selected = z[:, :, [b.block for b in blocks]]

            def record(grad):
                dy = grad.detach()[:, :, [b.row for b in blocks]]
                rows = torch.einsum("btu,btuk->ubk", dy, selected).cpu().numpy()
                for unit, values in zip(local, rows, strict=True):
                    captures[unit, projection] = values.astype("<f8")

            y.register_hook(record)

        return observe

    return layer


def collect_batch(model, prefixes, units, seed):
    """Match collect's first-window rule and random stream for up to eight documents."""
    units = tuple(units)
    if not units or len(set(units)) != len(units):
        raise ValueError("Expected distinct units")
    for u in units:
        if type(u.layer) is not int or not 0 <= u.layer < model.depth:
            raise ValueError("Invalid layer")
        for p in PROJS:
            b = getattr(u, p)
            if any(type(v) is not int or v < 0 for v in (b.row, b.block)):
                raise ValueError("Invalid block")
    documents = {}
    for prefix in prefixes:
        doc = prefix.document_id
        tokens = np.asarray(prefix.tokens)
        if (not isinstance(doc, str) or not doc or tokens.shape != (256,)
                or tokens.dtype.kind not in "iu" or tokens.min() < 0 or tokens.max() > 2**31 - 1):
            raise ValueError("Invalid document window")
        documents.setdefault(doc, tokens.astype("<i8"))
        if len(documents) > 8:
            raise ValueError("Expected at most eight documents")
    if not documents or type(seed) is not int or seed < 0:
        raise ValueError("Expected documents and a nonnegative seed")

    # Generator.choice(p=...) consumes one uniform per document. Reserve it
    # immediately after the position so batching does not change later draws.
    rng = np.random.default_rng(seed)
    positions, uniforms = zip(*((int(rng.integers(128, 255)), rng.random()) for _ in documents))
    ids = np.stack(list(documents.values()))[:, :max(positions)+1].copy()
    n = len(ids)
    rows = torch.arange(n, device=model.device)
    cols = torch.tensor(positions, device=model.device)
    saved = []
    with torch.no_grad():
        x = model.forward(ids, save=saved)
        last = x[rows, cols][:, None]
        probs = model.logits(last)[:, 0].double().softmax(-1).cpu().numpy()
    if not np.isfinite(probs).all():
        raise FloatingPointError("Invalid label distribution")
    draws = []
    for i, doc in enumerate(documents):
        cdf = probs[i].cumsum()
        label = int(np.searchsorted(cdf/cdf[-1], uniforms[i], side="right"))
        prefix_hash = hashlib.sha256(ids[i, :positions[i]+1].tobytes()).hexdigest()
        draws.append(Draw(doc, positions[i], label, 1/n, prefix_hash))

    labels = torch.tensor([[d.label] for d in draws], device=model.device)
    _, dx = loss_and_seed(model, last, labels=labels)
    # The summed head loss leaves separate, unscaled derivatives in each batch row.
    cotangent = torch.zeros_like(x)
    cotangent[rows, cols] = -dx[:, 0]
    captures = {}
    backward(model, saved, cotangent, observe=_observer(units, captures))

    samples = tuple(draws)
    manifest = _manifest(seed, samples)
    fragments = []
    for unit in units:
        for projection in PROJS:
            values = captures[unit, projection]
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite gradient")
            values.flags.writeable = False
            digest = _checksum(unit, projection, manifest, values)
            fragments.append(Fragment(unit, projection, samples, "H64", values, digest))
    return GradientBank(seed, samples, tuple(fragments))
