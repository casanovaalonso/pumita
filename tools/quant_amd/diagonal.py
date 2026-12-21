"""Calibration traces per H64 block, summed over individual predictive scores."""
import re

import numpy as np
import torch

from amd_q2 import rotate
from .batch_capture import collect_batch
from .model import PROJS
from .sensitivity import Block, Unit


@torch.no_grad()
def block_traces(x, dy, *, tile_rows=128):
    """Sum squared per-document derivatives. Never allocate B x out x in.

    At B=8, T<=256 and width<=12288, FP32 H64 holds <=96 MiB of
    rotated input (rotation has separate scratch). The largest score tile
    at 128 rows is 48 MiB, plus 96 MiB during conversion to FP64 for
    in-place squaring and summation (240 MiB including rotated input).
    The final 12288 x 64 or 4096 x 192 FP64 trace occupies 6 MiB.
    """
    if (x.ndim != 3 or dy.ndim != 3 or x.shape[:2] != dy.shape[:2]
            or x.device != dy.device or x.dtype != dy.dtype
            or x.dtype not in (torch.float32, torch.float64)
            or min(*x.shape, dy.size(2)) <= 0 or x.size(2) % 64
            or type(tile_rows) is not int or tile_rows <= 0):
        raise ValueError("Invalid H64 projection or unaligned score gradient")
    batch, length, width = x.shape
    rows = dy.size(2)
    traces = torch.empty((rows, width//64), dtype=torch.float64, device=x.device)
    z = rotate(x.reshape(-1, width)).reshape(batch, length, width)
    for start in range(0, rows, tile_rows):
        part = slice(start, start+tile_rows)
        # One matrix product per document, contracting only the time axis.
        scores = torch.bmm(dy[:, :, part].transpose(1, 2), z).double()
        traces[part] = scores.square_().view(batch, -1, width//64, 64).sum(
            (0, 3), dtype=torch.float64)
        del scores
    values = traces.cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite block sensitivity")
    return values


class _ObservedModel:
    """Keep M03's sampling and recomputation intact, adding hooks only on VJP."""
    def __init__(self, model, layers, tile_rows):
        self.model = model
        self.traces = {i: {} for i in layers}
        self.tile_rows = tile_rows

    def __getattr__(self, name):
        return getattr(self.model, name)

    def layer(self, x, i, gains, observe):
        if i not in self.traces:
            return self.model.layer(x, i, gains, observe)

        def attach(p, inputs, outputs):
            if p not in PROJS or inputs.shape[:2] != outputs.shape[:2]:
                raise ValueError("Unaligned projection")
            if observe is not None:
                observe(p, inputs, outputs)
            activations = inputs.detach()

            def record(grad):
                if p in self.traces[i]:
                    raise ValueError("Repeated projection")
                self.traces[i][p] = block_traces(activations, grad, tile_rows=self.tile_rows)

            outputs.register_hook(record)

        return self.model.layer(x, i, gains, attach)


def _validate_draws(draws, documents, hashes):
    for draw in draws:
        if (not isinstance(draw.document_id, str) or not draw.document_id.strip()
                or not isinstance(draw.prefix_sha256, str)
                or not re.fullmatch("[0-9a-f]{64}", draw.prefix_sha256)
                or type(draw.position) is not int or not 128 <= draw.position <= 254
                or type(draw.label) is not int or draw.label < 0
                or draw.weight != 1/len(draws)):
            raise ValueError("Invalid calibration draw")
        if draw.document_id in documents or draw.prefix_sha256 in hashes:
            raise ValueError("Repeated document or prefix in calibration")
        documents.add(draw.document_id)
        hashes.add(draw.prefix_sha256)


def collect_diagonal(model, prefixes, layers, seed, *, tile_rows=128, expected_draws=None):
    """Collect one M03-sized calibration shard. Return raw sums and draw manifest."""
    layers = tuple(layers)
    if (not layers or len(set(layers)) != len(layers)
            or any(type(i) is not int or not 0 <= i < model.depth for i in layers)):
        raise ValueError("Expected distinct eligible layers")
    prefixes = tuple(prefixes)
    if not 1 <= len(prefixes) <= 8 or len({p.document_id for p in prefixes}) != len(prefixes):
        raise ValueError("Expected one window per document in a shard of at most eight")
    wrapped = _ObservedModel(model, layers, tile_rows)
    # A probe forces the standard M03 capture and checks its row against
    # the independent tiled contraction without changing the model globally.
    first = Block(0, 0)
    probe = Unit(layers[0], first, first, first)
    bank = collect_batch(wrapped, prefixes, [probe], seed)
    _validate_draws(bank.sample_ids, set(), set())
    if expected_draws is not None:
        expected_draws = tuple(expected_draws)
        _validate_draws(expected_draws, set(), set())
        if bank.sample_ids != expected_draws:
            raise ValueError("Calibration draws differ from reference")
    for projections in wrapped.traces.values():
        if set(projections) != set(PROJS):
            raise ValueError("Incomplete FFN trace")
    for p in PROJS:
        raw = bank.fragment(probe, p).values
        if not np.isclose(wrapped.traces[probe.layer][p][0, 0], np.sum(raw**2),
                          rtol=1e-4, atol=1e-15):
            raise ValueError("M03 probe disagrees with block sensitivity")
    return wrapped.traces, bank.sample_ids


def accumulate_diagonal(shards, *, expected_count):
    """Stream disjoint calibration shards, preserving raw sums even for a short tail."""
    if type(expected_count) is not int or expected_count <= 0:
        raise ValueError("Invalid calibration count")
    documents, hashes = set(), set()
    totals = {}
    for traces, draws in shards:
        if not traces or (totals and traces.keys() != totals.keys()) or not 1 <= len(draws) <= 8:
            raise ValueError("Unaligned calibration shard")
        _validate_draws(draws, documents, hashes)
        if len(documents) > expected_count:
            raise ValueError("Too many calibration documents")
        for i, matrices in traces.items():
            if type(i) is not int or i < 0 or set(matrices) != set(PROJS):
                raise ValueError("Unexpected layer or projection")
            layer = totals.setdefault(i, {})
            for p in PROJS:
                a = matrices[p]
                if (not isinstance(a, np.ndarray) or a.ndim != 2 or min(a.shape) <= 0
                        or a.dtype != np.float64 or not np.isfinite(a).all() or (a < 0).any()
                        or (p in layer and layer[p].shape != a.shape)):
                    raise ValueError("Invalid sensitivity matrix")
                if p not in layer:
                    layer[p] = a.copy()
                else:
                    layer[p] += a
                    if not np.isfinite(layer[p]).all():
                        raise FloatingPointError("Sensitivity overflow")
            hidden, blocks = layer["gate"].shape
            if (layer["up"].shape != (hidden, blocks)
                    or layer["down"].shape != (64*blocks, hidden//64) or hidden % 64):
                raise ValueError("Mismatched FFN shapes")
    if len(documents) != expected_count:
        raise ValueError("Incomplete calibration")
    return totals
