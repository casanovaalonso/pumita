"""Inference-only Qwen4 BF16 PLE lookup without materializing the 40.96 GB table."""
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch


_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
_PARTS, _ROWS, _DIM = 128, 1_250_028, 128
_ROW_BYTES = 2 * _DIM


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate safetensors key")
    return result


def _locations(root):
    # Transformers' qwen4_moe_text conversion uses dot_natural_key and
    # Concatenate(dim=0). Neither file order nor JSON key order defines row IDs.
    expected = [f"{_PREFIX}shard_{i}.weight" for i in range(_PARTS)]
    found = {}
    for path in root.glob("model-*.safetensors"):
        size = path.stat().st_size
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= min(100_000_000, size - 8):
                raise ValueError(f"{path.name}: invalid safetensors header")
            header = json.loads(stream.read(length), object_pairs_hook=_unique)
        spans = []
        for key, desc in header.items():
            if not key.startswith(_PREFIX):
                continue
            if key not in expected or key in found:
                raise ValueError(f"unexpected or duplicate PLE shard: {key}")
            lo, hi = desc["data_offsets"]
            if (desc["dtype"] != "BF16" or desc["shape"] != [_ROWS, _DIM]
                    or type(lo) is not int or type(hi) is not int
                    or not 0 <= lo < hi <= size - 8 - length or hi - lo != _ROWS * _ROW_BYTES):
                raise ValueError(f"{path.name}: invalid PLE tensor: {key}")
            spans.append((lo, hi))
            found[key] = (path, 8 + length + lo)
        spans.sort()
        if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
            raise ValueError(f"{path.name}: overlapping PLE shards")
    if len(found) != _PARTS:
        raise ValueError(f"expected {_PARTS} PLE shards, found {len(found)}")
    return [found[key] for key in expected]


class ShardedEmbedding(torch.nn.Module):
    """CPU replacement for layer 1's ple.ple_embedding.ngram_embedding."""

    def __init__(self, root: Path):
        super().__init__()
        self._locations = _locations(Path(root))
        self.num_embeddings = _PARTS * _ROWS
        self.embedding_dim = _DIM
        # Qwen4MoeTextNGramEmbedding chooses the lookup device from weight.device.
        self.register_buffer("weight", torch.empty(0, device="cpu", dtype=torch.bfloat16), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.device.type != "cpu" or ids.dtype != torch.long:
            raise TypeError("PLE lookup requires CPU int64 IDs")
        flat = ids.reshape(-1).numpy()
        if flat.size and (flat.min() < 0 or flat.max() >= self.num_embeddings):
            raise IndexError("PLE row ID outside the padded vocabulary")
        output = np.empty((flat.size, _DIM), dtype="<u2")
        # Limit the temporary gather to 2 MiB. Read each distinct row once per
        # chunk in numeric order, keeping only the requested files open.
        with ExitStack() as stack:
            files = {}
            for start in range(0, flat.size, 8192):
                rows, inverse = np.unique(flat[start:start + 8192], return_inverse=True)
                data = np.empty((len(rows), _DIM), dtype="<u2")
                for dest, row in zip(data, rows):
                    part, local = divmod(int(row), _ROWS)
                    path, offset = self._locations[part]
                    if path not in files:
                        files[path] = stack.enter_context(path.open("rb", buffering=0))
                    stream = files[path]
                    stream.seek(offset + local * _ROW_BYTES)
                    if stream.readinto(dest) != _ROW_BYTES:
                        raise EOFError(f"{path.name}: truncated PLE row {row}")
                # unique guarantees valid indices. Avoid np.take's default
                # extra output buffer for mode="raise".
                np.take(data, inverse, axis=0, out=output[start:start + len(inverse)], mode="clip")
        return torch.from_numpy(output).view(torch.bfloat16).reshape(*ids.shape, _DIM)
