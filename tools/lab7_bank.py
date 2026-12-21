"""Read and build packed H64 expert banks for routed layer 7."""

import hashlib
import json
import os
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

if __package__:
    from .amd_q2 import MODEL, SIZE, decode, mx, pack, safe_open, torch
    from .p1 import expert
    from .p1_router import expert_samples
else:
    from amd_q2 import MODEL, SIZE, decode, mx, pack, safe_open, torch
    from p1 import expert
    from p1_router import expert_samples

LAYER = 7
EXPERTS = 512
SHAPES = ((4096, 768), (768, 4096))


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _check_id(i):
    if type(i) is not int or not 0 <= i < EXPERTS:
        raise ValueError(f'Invalid expert ID {i!r}')


@contextmanager
def originals(base, device):
    """Yield a layer-7 expert reader backed by verified MXFP4 shards."""
    hashes = json.loads((Path(base) / 'results/domain/model_sha256.json').read_bytes())
    index = json.loads((MODEL / 'consolidated.safetensors.index.json').read_bytes())['weight_map']
    if set(index.values()) != set(hashes):
        raise ValueError('Unexpected original model shard list')
    keys = [f'layers.{LAYER}.experts.{i}.w{m}.weight{suffix}'
            for i in range(EXPERTS) for m in (1, 2) for suffix in ('', '_scale')]
    shards = sorted({index[key] for key in keys})
    with ExitStack() as stack:
        files = {}
        for name in shards:
            path = MODEL / name
            if _digest(path) != hashes[name]:
                raise ValueError(f'Original model shard hash mismatch for {name}')
            files[name] = stack.enter_context(safe_open(path, framework='pt', device='cpu'))
        for name in shards:
            if not {key for key in keys if index[key] == name}.issubset(files[name].keys()):
                raise ValueError(f'Layer {LAYER} tensor missing from {name}')

        def weights(i):
            _check_id(i)
            matrices = tuple(mx(files, index, i, m, device, LAYER) for m in (1, 2))
            if tuple(w.shape for w in matrices) != SHAPES:
                raise ValueError(f'Invalid original weight shapes for expert {i}')
            return matrices

        yield weights


@contextmanager
def packed_bank(path, device):
    """Yield an expert reader returning H64 weights in the rotated basis."""
    with Path(path).open('rb') as stream:
        if os.fstat(stream.fileno()).st_size != EXPERTS * SIZE:
            raise ValueError(f'Invalid H64 bank size for {path}')

        def weights(i):
            _check_id(i)
            stream.seek(i * SIZE)
            matrices = []
            for shape in SHAPES:
                blob = stream.read(SIZE // 2)
                if len(blob) != SIZE // 2:
                    raise ValueError(f'Truncated H64 bank {path}')
                matrices.append(decode(blob, *shape).to(device))
            return tuple(matrices)

        yield weights


@torch.inference_mode()
def build(path, cal, weights, search, device):
    """Build and verify a single H64 bank before publishing it atomically."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    start = time.perf_counter()
    z, ids, g = cal
    if (any(t.device.type != 'cpu' for t in cal) or z.ndim != 2 or z.size(1) != SHAPES[0][1]
            or not torch.isfinite(z).all() or not torch.isfinite(g).all()
            or (ids >= EXPERTS).any() or (g < 0).any()):
        raise ValueError('Invalid layer-7 calibration')
    counts = []
    statistics = {}
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, prefix=f'.{path.name}.',
                                         suffix='.partial', delete=False) as stream:
            tmp = Path(stream.name)
            for i in range(EXPERTS):
                x, coeff = expert_samples(z, ids, g, i)
                counts.append(len(x))
                w1, w2 = weights(i)
                pairs = expert(w1, w2, x.to(device), coeff.to(device), search, statistics)
                for (q, s), shape in zip(pairs, SHAPES, strict=True):
                    if not torch.isfinite(s).all() or not (s > 0).all():
                        raise ValueError(f'Invalid H64 scales for expert {i}')
                    blob = pack(q, s)
                    if len(blob) != SIZE // 2 or q.shape != shape:
                        raise ValueError(f'Invalid H64 record for expert {i}')
                    torch.testing.assert_close(decode(blob, *shape), q.cpu(), rtol=0, atol=0)
                    stream.write(blob)
        if tmp.stat().st_size != EXPERTS * SIZE or sum(counts) != ids.numel():
            raise ValueError('Incomplete layer-7 bank')
        digest = _digest(tmp)
        os.link(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return dict(statistics, layer=LAYER, sha256=digest, seconds=time.perf_counter() - start,
                counts=counts, uncalibrated=counts.count(0))
