"""Reference row-wise affine table coding. Independent of GGUF tensor layouts."""
import numpy as np


def pack(rows, bits):
    """Two little-endian FP16 values (minimum, step), then low bits first."""
    rows = np.asarray(rows, dtype=np.float32)
    if (bits not in (2, 4) or rows.ndim != 2 or not rows.shape[1]
            or rows.shape[1] % 4 or not np.isfinite(rows).all()):
        raise ValueError("Invalid table rows or bit width")
    levels = (1 << bits) - 1
    low = rows.min(axis=1, keepdims=True)
    step = (rows.max(axis=1, keepdims=True) - low) / levels
    params = np.concatenate((low, step), axis=1)
    if np.any(np.abs(params) > np.finfo(np.float16).max):
        raise ValueError("Scale or offset outside FP16 range")
    header = params.astype("<f2")
    if np.any((step[:, 0] > 0) & (header[:, 1] == 0)):
        raise ValueError("Nonzero scale underflow")
    code = np.rint((rows - low) / np.where(step > 0, step, 1)).clip(0, levels).astype("u1")
    lanes = 8 // bits
    shifts = np.arange(lanes, dtype="u1") * bits
    body = np.bitwise_or.reduce(code.reshape(len(rows), rows.shape[1] // lanes, lanes) << shifts, axis=2)
    return np.concatenate((header.view("u1"), body), axis=1)


def unpack(data, bits):
    if (bits not in (2, 4) or data.ndim != 2 or data.dtype != np.uint8
            or data.shape[1] <= 4 or (data.shape[1] - 4) * 8 // bits % 4):
        raise ValueError("Invalid packed rows")
    params = data[:, :4].copy().view("<f2").astype("f")
    if not np.isfinite(params).all() or np.any(params[:, 1] < 0):
        raise ValueError("Invalid row header")
    shifts = np.arange(0, 8, bits, dtype="u1")
    codes = (data[:, 4:, None] >> shifts) & ((1 << bits) - 1)
    return params[:, :1] + params[:, 1:] * codes.reshape(len(data), (data.shape[1]-4)*len(shifts))


def hottest(counts, n):
    """Return exactly n high-precision rows, breaking ties by original row ID."""
    counts = np.asarray(counts)
    if (counts.ndim != 1 or counts.dtype.kind not in "iu" or np.any(counts < 0)
            or not isinstance(n, (int, np.integer)) or not 0 <= n <= len(counts)):
        raise ValueError("Invalid frequency budget")
    mask = np.zeros(len(counts), dtype=bool)
    mask[np.argsort(~counts, kind="stable")[:n]] = True
    return mask


def encode_table(rows, high):
    """Bit mask followed by low then high rows in ascending source order."""
    if high.dtype != bool or high.shape != (len(rows),):
        raise ValueError("Invalid precision mask")
    out = bytearray(np.packbits(high, bitorder="little").tobytes())
    for bits, mask in ((2, ~high), (4, high)):
        for start in range(0, len(rows), 65536):
            sl = slice(start, start + 65536)
            out.extend(pack(rows[sl][mask[sl]], bits).tobytes())
    return out


def decode_table(data, count, width):
    """Decode a complete table with known dimensions from the model."""
    offset = (count + 7) // 8
    if count <= 0 or width <= 0 or width % 4 or len(data) < offset:
        raise ValueError("Invalid dimensions or mask")
    high = np.unpackbits(np.frombuffer(data, "u1", offset), bitorder="little", count=count).astype(bool)
    expected = offset + count * (4 + width // 4) + int(high.sum()) * (width // 4)
    if len(data) != expected:
        raise ValueError("Incorrect table length")
    result = np.empty((count, width), dtype="f")
    for bits, mask in ((2, ~high), (4, high)):
        stride = 4 + width * bits // 8
        for start in range(0, count, 65536):
            sl = slice(start, start + 65536)
            size = int(mask[sl].sum()) * stride
            data_rows = np.frombuffer(data, "u1", size, offset).reshape(-1, stride)
            result[sl][mask[sl]] = unpack(data_rows, bits)
            offset += size
    return result


def window_metrics(ids, teacher, trial):
    """Mean next-token NLL and forward KL per fixed-length window."""
    import torch
    if (teacher.shape != trial.shape or ids.shape != teacher.shape[:2]
            or teacher.ndim != 3 or ids.shape[1] < 2):
        raise ValueError("Invalid aligned logits")
    chunks = []
    for sl in range(0, len(ids), 4):
        rows = slice(sl, sl + 4)
        ref = teacher[rows, :-1].float().log_softmax(-1)
        lp = trial[rows, :-1].float().log_softmax(-1)
        nll = -lp.gather(-1, ids[rows, 1:, None]).mean((1, 2), dtype=torch.float64)
        kl = (ref.exp() * (ref - lp)).sum(-1, dtype=torch.float64).mean(1)
        chunks.append(torch.stack([nll, kl], 1))
    result = torch.cat(chunks).cpu().numpy()
    if not np.isfinite(result).all() or np.any(result[:, 1] < -1e-6):
        raise ValueError("Invalid logits or KL")
    return result
