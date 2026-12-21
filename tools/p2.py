"""H64 trellis codec for already rotated weights and calibration."""
import torch

GROUP = 64
CHUNK = 512
ENCODE_WORKSPACE_BYTES = 128 * 1024**2


def _path_workspace_per_group(states, beam):
    # One uint8 predecessor choice per quartet and position. Reserve room for
    # FP32 costs, int64 indices, and stable-sort scratch in the beam case.
    history = GROUP * (states // 4)
    state_work = states * (64 if 0 < beam < states else 32)
    group_work = GROUP * 16
    return history + state_work + group_work


def _encode_batch_size(states, beam):
    return ENCODE_WORKSPACE_BYTES // _path_workspace_per_group(states, beam)


def table(k, seed, device, gaussian_steps=0):
    """Optionally fit a shared table on normalized Gaussian groups, without DEV."""
    if k not in (6, 8, 12):
        raise ValueError("P2 supports k=6, 8 or 12")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if type(gaussian_steps) is not int or gaussian_steps<0:
        raise ValueError("Invalid Gaussian training steps")
    values = torch.randn(1 << k, generator=generator, dtype=torch.float32).to(device)
    if not gaussian_steps:
        return values
    import numpy as np
    generator.manual_seed(7774+seed)
    batch = min(4096, _encode_batch_size(len(values), 0))
    for step in range(gaussian_steps):
        samples = torch.randn(4096, GROUP, generator=generator).to(device)
        samples = samples/samples.square().mean(1,keepdim=True).sqrt()
        paths = [_paths(w, torch.ones_like(w), w.new_ones(len(w)), values)
                 for w in samples.split(batch)]
        states = _states(torch.cat(paths), k).flatten().cpu().numpy()
        # Fixed-order CPU reductions make table fitting repeatable.
        sums = np.bincount(states,weights=samples.flatten().cpu().numpy(),minlength=len(values))
        counts = np.bincount(states,minlength=len(values))
        centers = torch.from_numpy(sums/np.maximum(counts,1)).float().to(device)
        rate = .8*(1-step/gaussian_steps)+.05
        values = torch.where(torch.from_numpy(counts>0).to(device),values.lerp(centers,rate),values)
    return values


def _paths(weights, diagonal, scales, t, beam=0):
    """Choose one path per group for fixed scales and additive costs."""
    batch, length = weights.shape
    states = t.numel()
    quartets = states // 4
    # Four consecutive destinations share the same ordered predecessors.
    costs = weights.new_full((batch, states), torch.inf)
    costs[:, 0] = 0
    history = torch.empty((length, batch, quartets), dtype=torch.uint8, device=t.device)
    values = scales[:, None] * t
    for pos in range(length):
        best, choice = costs.view(batch, 4, quartets).min(dim=1)
        penalty = diagonal[:, pos, None] * (weights[:, pos, None] - values).square()
        costs = (best.unsqueeze(-1) + penalty.view(batch, quartets, 4)).view(batch, states)
        # The state can exceed 255. Store just which of four predecessors
        # won; the remaining bits are available from the destination.
        history[pos] = choice
        if 0 < beam < states:
            # A history dominated at the same state can never improve an
            # additive future cost. Break equal-cost ranks by state index.
            order = costs.argsort(dim=1, stable=True)
            costs.scatter_(1, order[:, beam:], torch.inf)

    path = torch.empty((batch, length), dtype=torch.uint8, device=t.device)
    groups = torch.arange(batch, device=t.device)
    state = costs.argmin(dim=1)
    for pos in reversed(range(length)):
        path[:, pos] = state & 3
        quartet = state >> 2
        state = quartet + quartets * history[pos, groups, quartet].long()
    return path


def _block_ldl(x):
    """Factor H = X.T X + ridge I as L D L.T, with identity diagonal blocks.

    The ROCm Windows build lacks GPU Cholesky. Factor once per expert matrix
    in double precision on CPU. Only the feedback and diag(D) go to the GPU.
    """
    import numpy as np
    a = x.detach().to(device="cpu", dtype=torch.float64).numpy()
    n = a.shape[1]
    h = a.T @ a
    ridge = .1 * h.diagonal().mean()
    if ridge == 0:
        return None
    h.flat[::n+1] += ridge
    chol = np.linalg.cholesky(h)
    del h
    # C = L B with B block-diagonal, B_ii = C_ii and D_ii = B_ii B_ii.T.
    blocks = n // GROUP
    columns = chol.reshape(n, blocks, GROUP).transpose(1, 0, 2)
    b = columns.reshape(blocks, blocks, GROUP, GROUP)[np.arange(blocks), np.arange(blocks)]
    diagonal = np.einsum("bij,bij->bi", b, b)
    # Normalize with independent 64x64 factors. Avoid a dense inverse of H.
    normalized = columns @ np.linalg.inv(b)
    lower = normalized.transpose(1, 0, 2).reshape(n, n)
    return tuple(torch.from_numpy(v.astype(np.float32, order="C")).to(x.device)
                 for v in (lower, diagonal))


def _ldlq_codes(w, scales, t, beam, batch_size, factor):
    """Right-to-left block LDLQ. Each 64-column block is a complete trellis."""
    lower, diagonal = factor
    rows, cols = w.shape
    k = t.numel().bit_length() - 1
    error = torch.empty_like(w)
    codes = torch.empty_like(w, dtype=torch.uint8)
    for j in reversed(range(cols // GROUP)):
        start, end = j * GROUP, (j+1) * GROUP
        original = w[:, start:end]
        target = original
        if end < cols:
            target = original + error[:, end:] @ lower[end:, start:end]
        s = scales[:, j].float()
        for i in range(0, rows, batch_size):
            batch = slice(i, min(i + batch_size, rows))
            block = target[batch]
            codes[batch, start:end] = _paths(block, diagonal[j].expand_as(block), s[batch], t, beam)
        # Feed back W-Q, not target-Q. Scales are the actual stored FP16 values.
        decoded = t[_states(codes[:, start:end], k)] * s[:, None]
        error[:, start:end] = original - decoded
    return codes.reshape(-1, GROUP)


@torch.inference_mode()
def encode(w, x, t, beam=0, *, ldlq=False):
    """Pack row-major symbols, then row-major FP16 group scales.

    Zero beam selects exact Viterbi. Positive beams cap surviving distinct
    states at each position. The group scale is fixed to the weight RMS,
    rounded to FP16 before either search.
    """
    if w.ndim != 2 or x.ndim != 2 or w.shape[1] != x.shape[1]:
        raise ValueError("Expected weight and calibration matrices with matching widths")
    rows, cols = w.shape
    if not rows or not cols or cols % GROUP:
        raise ValueError("Expected nonempty weight rows with width divisible by 64")
    if t.ndim != 1 or t.numel() not in (64, 256, 4096) or t.dtype != torch.float32:
        raise ValueError("Expected a k=6, 8 or 12 FP32 table")
    if w.device != t.device or x.device != t.device:
        raise ValueError("Weights, calibration, and table must share a device")
    if not isinstance(beam, int) or beam < 0:
        raise ValueError("Expected nonnegative integer beam")

    if not all(torch.isfinite(value).all() for value in (w, x, t)):
        raise ValueError("Weights, calibration, and table must be finite")

    weights = w.float().reshape(-1, GROUP)
    scales = weights.square().mean(dim=1).sqrt().clamp(2**-24, 65504).half()
    batch_size = _encode_batch_size(t.numel(), beam)
    factor = _block_ldl(x) if ldlq and len(x) else None
    if factor is not None:
        codes = _ldlq_codes(w.float(), scales.view(rows, -1), t, beam, batch_size, factor)
        return _pack(codes, scales)

    diagonal = x.float().square().sum(dim=0)
    diagonal = diagonal + 0.1 * diagonal.mean()
    # With no observed energy, fall back to unweighted weight error.
    diagonal = torch.where(diagonal.max() > 0, diagonal, 1.0).reshape(-1, GROUP)

    codes = torch.empty_like(weights, dtype=torch.uint8)
    for start in range(0, len(weights), batch_size):
        end = min(start + batch_size, len(weights))
        blocks = torch.arange(start, end, device=t.device) % len(diagonal)
        codes[start:end] = _paths(weights[start:end], diagonal[blocks], scales[start:end].float(), t, beam)
    return _pack(codes, scales)


def _pack(codes, scales):
    a, b, c, d = codes.reshape(len(codes), -1, 4).unbind(-1)
    packed = a | (b << 2) | (c << 4) | (d << 6)
    return packed.cpu().numpy().tobytes() + scales.cpu().numpy().astype("<f2", copy=False).tobytes()


def _unpack_codes(data):
    codes = torch.stack([(data >> shift) & 3 for shift in (0, 2, 4, 6)], dim=-1)
    return codes.reshape(-1, GROUP)


def _states(codes, k):
    codes = codes.short()
    states = codes.clone()
    for lag in range(1, k // 2):
        states[:, lag:] |= codes[:, :-lag] << (2 * lag)
    return states.long()

def _unpack_scales(data):
    pairs = data.reshape(-1, 2).short()
    return (pairs[:, 0] | (pairs[:, 1] << 8)).view(torch.float16).float()

@torch.inference_mode()
def decode(blob, rows, cols, t):
    """Return rotated, reconstructed FP32 weights on the table device."""
    if rows <= 0 or cols <= 0 or cols % GROUP:
        raise ValueError("Expected nonempty weight rows with width divisible by 64")
    k = {64: 6, 256: 8, 4096: 12}.get(t.numel())
    if k is None or t.ndim != 1 or t.dtype != torch.float32:
        raise ValueError("Expected a k=6, 8 or 12 FP32 table")
    if not torch.isfinite(t).all():
        raise ValueError("Table must be finite")
    n = rows * cols // 4
    if len(blob) != n + rows * cols // GROUP * 2:
        raise ValueError("Unexpected trellis record length")
    data = torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(t.device)
    scales = _unpack_scales(data[n:])
    codes = _unpack_codes(data[:n])
    weights = torch.empty_like(codes, dtype=torch.float32)
    # Integer states require at most 8 MiB per batch of 16,384 groups.
    batch = 16384
    for start in range(0, len(codes), batch):
        states = _states(codes[start:start + batch], k)
        weights[start:start + batch] = t[states] * scales[start:start + batch, None]
    return weights.reshape(rows, cols)


@torch.inference_mode()
def rerank(w, x, t, blobs):
    """Select the lowest full regularized calibration loss per row.

    Candidate order breaks ties. Symbols and scales for a row come from the
    same candidate, preserving the reconstruction and the input record size.
    """
    if w.ndim != 2 or x.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("Expected weight and calibration matrices with matching widths")
    if w.device != t.device or x.device != t.device:
        raise ValueError("Weights, calibration, and table must share a device")
    if not all(torch.isfinite(value).all() for value in (w, x)):
        raise ValueError("Weights and calibration must be finite")

    w, x = w.float(), x.float()
    rows, cols = w.shape
    if not rows or not cols or cols % GROUP:
        raise ValueError("Expected nonempty weight rows with width divisible by 64")
    blobs = tuple(blobs)
    if not blobs:
        raise ValueError("Expected at least one candidate record")
    ridge = 0.1 * x.square().sum() / cols
    best = w.new_full((rows,), torch.inf)
    winner = torch.zeros(rows, device=t.device, dtype=torch.long)
    for index, blob in enumerate(blobs):
        error = w - decode(blob, rows, cols, t)
        loss = (error @ x.T).square().sum(dim=1) + ridge * error.square().sum(dim=1)
        improved = loss < best
        winner.masked_fill_(improved, index)
        best = torch.minimum(best, loss)

    code_width = cols // 4
    scale_width = 2 * cols // GROUP
    offset = rows * code_width
    code_rows, scale_rows = [], []
    for row, index in enumerate(winner.tolist()):
        record = blobs[index]
        code_rows.append(record[row * code_width:(row + 1) * code_width])
        scale_rows.append(record[offset + row * scale_width:offset + (row + 1) * scale_width])
    return b"".join(code_rows + scale_rows)


@torch.inference_mode()
def fit_table(w, x, t, blob):
    """Fit table values by diagonal least squares with fixed paths and scales.

    Supply calibration activations in x. Keep the existing value for every
    state that has zero observation weight.
    """
    if w.ndim != 2 or x.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("Expected weight and calibration matrices with matching widths")
    if w.device != t.device or x.device != t.device:
        raise ValueError("Weights, calibration, and table must share a device")
    if not all(torch.isfinite(value).all() for value in (w, x, t)):
        raise ValueError("Weights, calibration, and table must be finite")
    if t.ndim != 1 or t.numel() not in (64, 256, 4096) or t.dtype != torch.float32:
        raise ValueError("Expected a k=6, 8 or 12 FP32 table")
    rows, cols = w.shape
    if not rows or not cols or cols % GROUP:
        raise ValueError("Expected nonempty weight rows with width divisible by 64")
    n = rows * cols // 4
    if len(blob) != n + rows * cols // GROUP * 2:
        raise ValueError("Unexpected trellis record length")

    data = torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(t.device)
    codes = _unpack_codes(data[:n])
    scales = _unpack_scales(data[n:])
    if not torch.isfinite(scales).all():
        raise ValueError("Scales must be finite")
    k = t.numel().bit_length() - 1
    weights = w.float().reshape(-1, GROUP)
    diagonal = x.float().square().sum(dim=0)
    diagonal = (diagonal + 0.1 * diagonal.mean()).reshape(-1, GROUP)
    numerator, denominator = torch.zeros_like(t), torch.zeros_like(t)
    for start in range(0, len(codes), CHUNK):
        end = min(start + CHUNK, len(codes))
        blocks = torch.arange(start, end, device=t.device) % len(diagonal)
        states = _states(codes[start:end], k).flatten()
        scale = scales[start:end, None]
        factors = diagonal[blocks] * scale
        numerator.scatter_add_(0, states, (factors * weights[start:end]).flatten())
        denominator.scatter_add_(0, states, (factors * scale).flatten())
    return torch.where(denominator > 0, numerator / denominator, t)
