"""Aligned predictive score rows for selected Qwen FFN blocks."""
from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Sequence

import numpy as np
import torch

from amd_q2 import rotate
from .finetune import backward, loss_and_seed
from .model import PROJS


@dataclass(frozen=True)
class Prefix:
    document_id: str
    tokens: Sequence[int]


@dataclass(frozen=True)
class Block:
    row: int
    block: int  # zero-based within the rotated row


@dataclass(frozen=True)
class Unit:
    layer: int
    gate: Block
    up: Block
    down: Block


@dataclass(frozen=True)
class Draw:
    document_id: str
    position: int
    label: int
    weight: float  # probability mass, not its square root
    prefix_sha256: str


@dataclass(frozen=True)
class Fragment:
    unit: Unit
    projection: str
    sample_ids: tuple[Draw, ...]
    basis: str
    values: np.ndarray  # raw scores, before sqrt(weight)
    checksum: str


def _checksum(unit, projection, manifest_hash, values):
    h = hashlib.sha256(manifest_hash)
    h.update(json.dumps([asdict(unit), projection, "H64"], sort_keys=True).encode())
    h.update(values.tobytes())
    return h.hexdigest()


def _manifest(seed, draws):
    data = json.dumps([seed, [asdict(d) for d in draws]], allow_nan=False, sort_keys=True)
    return hashlib.sha256(data.encode()).digest()


@dataclass(frozen=True)
class GradientBank:
    seed: int
    sample_ids: tuple[Draw, ...]
    fragments: tuple[Fragment, ...]

    def _checked(self, unit):
        n = len(self.sample_ids)
        selected = [f for f in self.fragments if f.unit == unit]
        if tuple(f.projection for f in selected) != PROJS:
            raise ValueError("Missing or repeated projection")
        manifest = _manifest(self.seed, self.sample_ids)
        for f in selected:
            if (f.sample_ids != self.sample_ids or f.basis != "H64"
                    or f.values.shape != (n, 64) or f.values.dtype != "<f8"
                    or not np.isfinite(f.values).all()
                    or f.checksum != _checksum(unit, f.projection, manifest, f.values)):
                raise ValueError("Invalid or misaligned gradient fragment")
        return selected

    def fragment(self, unit, projection):
        return self._checked(unit)[PROJS.index(projection)]

    def matrix(self, unit):
        """Return G, validating fragment identity and row order before concatenation."""
        selected = self._checked(unit)
        return np.concatenate([f.values for f in selected], axis=1) / np.sqrt(len(self.sample_ids))


def observer(units, captures):
    """Observe one draw. Reduce over causal positions, never across documents."""
    def layer(i):
        local = [u for u in units if u.layer == i]
        if not local:
            return None

        def observe(p, x, y):
            if x.shape[0] != 1 or x.shape[-1] % 64:
                raise ValueError("Expected one document and full H64 blocks")
            # H64 interleaves the entire width before forming contiguous blocks.
            z = rotate(x.detach()[0]).reshape(x.size(1), -1, 64)
            blocks = [getattr(u, p) for u in local]
            if any(b.row >= y.size(-1) or b.block >= z.size(1) for b in blocks):
                raise ValueError("Block outside matrix")

            def record(grad):
                dy = grad.detach()[0, :, [b.row for b in blocks]]
                rows = torch.einsum("tu,tuk->uk", dy, z[:, [b.block for b in blocks]])
                for unit, row in zip(local, rows.cpu()):
                    captures[unit, p] = row

            y.register_hook(record)

        return observe

    return layer


def collect(model, prefixes, units, seed):
    """Use the first supplied 256-token window per document in input order."""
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
    if not documents or type(seed) is not int or seed < 0:
        raise ValueError("Expected documents and a nonnegative seed")
    rng = np.random.default_rng(seed)
    n = len(documents)
    arrays = {(u, p): np.empty((n, 64), "<f8") for u in units for p in PROJS}
    draws = []
    for index, (doc, tokens) in enumerate(documents.items()):
        pos = int(rng.integers(128, 255))
        ids = tokens[None, :pos+1]
        saved = []
        with torch.no_grad():
            x = model.forward(ids, save=saved)
            last = x[:, -1:]
            probs = model.logits(last)[0, 0].double().softmax(-1).cpu().numpy()
        label = int(rng.choice(len(probs), p=probs))
        draws.append(Draw(doc, pos, label, 1 / n, hashlib.sha256(ids.tobytes()).hexdigest()))
        _, dx = loss_and_seed(model, last, labels=torch.tensor([[label]], device=model.device))
        cotangent = torch.zeros_like(x)
        cotangent[:, -1:] = -dx  # NLL -> log probability
        captures = {}
        backward(model, saved, cotangent, observe=observer(units, captures))
        for key, array in arrays.items():
            array[index] = captures[key].numpy()

    samples = tuple(draws)
    manifest = _manifest(seed, samples)
    fragments = []
    for (unit, projection), values in arrays.items():
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite gradient")
        values.flags.writeable = False
        digest = _checksum(unit, projection, manifest, values)
        fragments.append(Fragment(unit, projection, samples, "H64", values, digest))
    return GradientBank(seed, samples, tuple(fragments))
