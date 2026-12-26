"""Verified H64 routed matrices for the eager text evaluator."""

import hashlib
from functools import partial

import numpy as np
import torch

from pumita.adapters.mistral5_nano import SPEC
from pumita.core import ModelSpec
from pumita.pipeline import verify_export
from pumita.quantizers import decode_matrix
from pumita.quantizers._reference import load_levels
from pumita.storage import digest, read


def inverse_blocks(raw, levels, cols):
    """Expand a batch of [rows, cols/64, 18] blocks to BF16 weights.

    Each symbol extends a circular six-symbol window. Walsh butterfly sums
    use FP64 to match the CPU reference before rounding through FP32.
    """
    if raw.dtype != torch.uint8 or raw.ndim != 4 or raw.shape[2:] != (cols // 64, 18) or cols % 64:
        raise ValueError("Invalid H64 projection")
    n, rows = raw.shape[:2]
    packed = raw.reshape(-1, 18)
    scale = packed[:, :2].contiguous().view(torch.float16).float()
    if not ((scale > 0) & torch.isfinite(scale)).all():
        raise ValueError("Bad H64 scales")
    data = packed[:, 2:].int()
    # Previous two bytes, including wrap-around, followed by the current byte.
    bits = (data << 16) | (data.roll(1, 1) << 8) | data.roll(2, 1)
    states = torch.stack([(bits >> shift) & 4095 for shift in (6, 8, 10, 12)], -1)
    # The window above is chronological from low to high. The codebook
    # stores the newest symbol in the two least significant bits.
    k = torch.arange(4096, device=raw.device, dtype=torch.int32)
    reverse = sum(((k >> (2 * i)) & 3) << (10 - 2 * i) for i in range(6))
    levels = levels.index_select(0, reverse)
    y = (levels.index_select(0, states.reshape(-1)).view(-1, 64) * scale).double()
    for stride in (1, 2, 4, 8, 16, 32):
        a, b = y.view(-1, 2, stride).unbind(1)
        y = torch.stack((a + b, a - b), 1)
    grouped = (y / 8).view(n, rows, cols // 64, 64)
    k = np.arange(1, cols + 1, dtype="uint32")
    neg = ((k * 2654435761) ^ (k * k * 2246822519)) >> 31
    signs = torch.from_numpy(np.where(neg, -1.0, 1.0).astype("f")).to(raw.device)
    return (grouped.transpose(2, 3).reshape(n, rows, cols).float() * signs).bfloat16()


class Archive:
    """Verify all receipts first. Recheck each payload on its actual read."""

    def __init__(self, root, table, calibration_id):
        self.root = root
        self.table = table
        self.meta = verify_export(root)
        run = read(root / "run.json")
        if (
            ModelSpec(**self.meta["spec"]) != SPEC
            or run["calibration"]["identity"] != calibration_id
            or self.meta["table_sha256"] != digest(table)
            or any(tuple(c) != ("h64", "h64") for c in self.meta["precision"]["decisions"].values())
        ):
            raise ValueError("Expected this calibration's uniform H64 Mistral 5 Nano archive")
        self.levels = torch.from_numpy(load_levels(table).copy())
        self.checked = set()

    def layer(self, ordinal):
        return partial(self.project, ordinal)

    def project(self, ordinal, active, device):
        levels = self.levels.to(device)

        def matrix(role):
            rows, cols = SPEC.shape(role)
            buffers = []
            for expert in active:
                entry = self.meta["experts"][ordinal * SPEC.experts + expert]
                if (entry["layer"], entry["expert"]) != (ordinal, expert):
                    raise ValueError("Unexpected order of archive experts")
                info = entry["matrices"][role]
                buf = (self.root / info["path"]).read_bytes()
                if hashlib.sha256(buf).hexdigest() != info["sha256"]:
                    raise ValueError("Changed H64 matrix")
                buffers.append(buf)
            payload = np.frombuffer(b"".join(buffers), dtype=np.uint8).copy()
            raw = torch.from_numpy(payload).view(len(active), rows, cols // 64, 18).to(device)
            value = inverse_blocks(raw, levels, cols)
            # Check one complete projection of each shape per layer.
            if (ordinal, role) not in self.checked:
                expected = decode_matrix(buffers[0], rows, cols, "h64", self.table)
                if not torch.equal(value[0].cpu(), torch.from_numpy(expected).bfloat16()):
                    raise ValueError(f"CPU/HIP H64 decode mismatch at layer {ordinal}, {role}")
                self.checked.add((ordinal, role))
            return value

        return matrix("up"), matrix("down")
