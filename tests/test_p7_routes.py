"""Exercise a stored P7 bank with ten weighted routes per token."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import p7
import p7_lab as lab


SHAPES = ((64, 64), (64, 64))
COUNT = 11
RECIPE = p7.Recipe(w1_bits=6, w2_bits=8, sweeps=1, kernel_budget=1)


def make_fixture(folder, device="cpu"):
    rng = torch.Generator().manual_seed(751)
    weights = [
        tuple(torch.randn(shape, generator=rng).mul(0.12).to(device) for shape in SHAPES)
        for _ in range(COUNT)
    ]
    outputs = []
    for tokens, active in ((3, range(10)), (2, range(1, 11))):
        x = torch.randn(tokens, 64, generator=rng)
        ids = torch.tensor(list(active))[torch.rand(tokens, 10, generator=rng).argsort(1)]
        gates = torch.rand(tokens, 10, generator=rng).add(0.1)
        outputs.append((x, ids, gates / gates.sum(1, keepdim=True)))
    cal, dev = outputs
    projection = (torch.linspace(0.5, 1.5, 64), torch.randn(96, 64, generator=rng))
    meta = lab.build(folder, cal, weights.__getitem__, RECIPE, device, "ten-routes",
                     shapes=SHAPES, count=COUNT, proj=projection)
    return meta, cal, dev, weights, projection


def read_records(folder):
    raw = (folder / "tables.bin").read_bytes()
    split = 4 << RECIPE.w1_bits
    table_bytes = raw[:split], raw[split:]
    tables = [torch.frombuffer(bytearray(blob), dtype=torch.float32) for blob in table_bytes]
    bank = (folder / "experts.bin").read_bytes()
    widths = [math.prod(shape) * 18 // 64 for shape in SHAPES]
    size = sum(widths)
    if len(bank) != COUNT * size:
        raise AssertionError(f"Unexpected bank length {len(bank)}")
    records = [(bank[i:i + widths[0]], bank[i + widths[0]:i + size])
               for i in range(0, len(bank), size)]
    return records, tables


def dense_rotation(x, seed):
    """Build the signed Hadamard basis directly, using Python integer arithmetic."""
    cols = x.shape[-1]
    signs = []
    for j in range(1, cols + 1):
        bit = ((j * 2654435761) ^ (j * j * 2246822519)) >> 31 & 1
        if seed:
            z = (j + seed * 0x9E3779B9) & 0xFFFFFFFF
            z = ((z ^ (z >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
            z = ((z ^ (z >> 15)) * 0x846CA68B) & 0xFFFFFFFF
            bit ^= (z ^ (z >> 16)) >> 31
        signs.append(1 - 2 * bit)
    basis = torch.tensor([[(-1)**((i & j).bit_count()) for j in range(64)]
                          for i in range(64)], dtype=torch.float64) / 8
    groups = (x.double() * torch.tensor(signs)).reshape(-1, 64, cols // 64)
    return (groups.transpose(1, 2) @ basis).reshape_as(x)


def dense_output(x, w1, w2, seeds=None):
    if seeds is not None:
        x = dense_rotation(x, seeds[0])
    hidden = (16 * (x.double() @ w1.double().T / 16).tanh()).clamp_min(0).square()
    if seeds is not None:
        hidden = dense_rotation(hidden, seeds[1])
    return hidden @ w2.double().T


def mix(routes, expert_outputs):
    _, ids, gates = routes
    return (expert_outputs[torch.arange(len(ids))[:, None], ids] * gates[..., None]).sum(1)


class RoutedBank(unittest.TestCase):
    def assert_bank(self, device):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            meta, cal, dev, weights, projection = make_fixture(folder, device)
            records, tables = read_records(folder)
            audit = lab.read(folder / "audit.json")
            outputs = []
            reference = []
            for expert, (record, seeds, (w1, w2)) in enumerate(zip(records, meta["seeds"], weights)):
                pair = [p7.unpack(blob, shape, table, "cpu")
                        for blob, shape, table in zip(record, SHAPES, tables)]
                x = torch.cat((cal[0], dev[0]))
                outputs.append(dense_output(x, *pair, seeds))
                reference.append(dense_output(x, w1.cpu(), w2.cpu()))
                a, _ = torch.where(cal[1] == expert)
                final = (outputs[-1][a] - reference[-1][a]).square().sum()
                torch.testing.assert_close(final.item(), audit["experts"][expert]["final"],
                                           rtol=5e-5, atol=2e-6)
            self.assertEqual(audit["experts"][-1]["final"], 0)
            self.assertTrue((dev[1] == COUNT - 1).any())
            outputs = torch.stack(outputs, dim=1)
            ref = mix(cal, torch.stack(reference, dim=1)[:len(cal[0])]).float()
            actual_cal = lab.replay(folder, cal, device, meta)
            actual_dev = lab.replay(folder, dev, device, meta)
            torch.testing.assert_close(actual_cal, mix(cal, outputs[:len(cal[0])]).float(),
                                       rtol=3e-5, atol=2e-6)
            torch.testing.assert_close(actual_dev, mix(dev, outputs[len(cal[0]):]).float(),
                                       rtol=3e-5, atol=2e-6)
            compensation = audit["compensation"]
            self.assertTrue(compensation["changed_experts"])
            self.assertEqual(sorted(compensation["changed_experts"]),
                             [i for i,r in enumerate(audit["experts"]) if r["p5_changed"]])
            self.assertLessEqual(compensation["block_after"], compensation["block_before"])
            torch.testing.assert_close(
                lab.projected_error(ref, actual_cal - ref, projection),
                compensation["block_after"], rtol=5e-5, atol=2e-6,
            )

    def test_cpu(self):
        self.assert_bank("cpu")

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "ROCm GPU required")
    def test_rocm(self):
        self.assert_bank("cuda")
