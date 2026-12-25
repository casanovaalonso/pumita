"""CPU arithmetic and real-checkpoint suffix contracts for Nano wide residuals."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch teacher")

import torch

from scripts.nano_text.residual import final_read, initialize, read, write


class NanoResidualTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator(device="cpu").manual_seed(5197)
        self.weights = {}
        for branch in ("attention", "ffn"):
            prefix = f"{branch}_connection."
            self.weights[prefix + "reader.read_logit"] = torch.tensor(
                [-0.75, 0.35, 1.5], dtype=torch.bfloat16
            )
            self.weights[prefix + "writer.write_logit"] = torch.tensor(
                [-1.25, 0.6, 2.0], dtype=torch.bfloat16
            )
            self.weights[prefix + "writer.discount.retention_logit"] = torch.tensor(
                [-1.0, 0.25, 1.0], dtype=torch.bfloat16
            )
            self.weights[f"{branch}_norm.weight"] = self.random((3072,), scale=0.2) + 1
        self.weights["shortcut_moe_reader.read_logit"] = torch.tensor([2.0, -0.5, 0.25], dtype=torch.bfloat16)
        self.weights["shortcut_moe_pre_norm.weight"] = self.random((3072,), scale=0.2) + 1
        self.weights["wide_residual_readout.read_logit"] = torch.tensor(
            [0.1, 1.25, -2.0], dtype=torch.bfloat16
        )
        self.weights["norm.weight"] = self.random((3072,), scale=0.2) + 1
        self.requests = []

    def random(self, shape, *, scale=1.0):
        return (torch.randn(shape, generator=self.generator, device="cpu") * scale).to(torch.bfloat16)

    def w(self, suffix):
        self.requests.append(suffix)
        return self.weights[suffix]

    def reference_read(self, streams, read_key, norm_key):
        # Literal independent form of the reference read and fused RMS boundary.
        factors = torch.sigmoid(self.weights[read_key].float()).to(streams.dtype)
        mixed = (streams.double() * factors.double().view(1, 1, 3, 1)).sum(dim=-2)
        x = mixed.to(self.weights[norm_key].dtype).float()
        expected = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5)
        return (expected * self.weights[norm_key].float()).to(self.weights[norm_key].dtype)

    def test_initialization_preserves_storage_dtype_and_copies_each_stream(self):
        for dtype in (torch.bfloat16, torch.float32):
            hidden = self.random((2, 4, 3072)).to(dtype)
            streams = initialize(hidden)
            self.assertEqual(streams.shape, (2, 4, 3, 3072))
            self.assertEqual(streams.dtype, dtype)
            for index in range(3):
                torch.testing.assert_close(streams[..., index, :], hidden, rtol=0, atol=0)
            streams[..., 0, :].zero_()
            torch.testing.assert_close(streams[..., 1, :], hidden, rtol=0, atol=0)
            self.assertTrue(hidden.abs().sum() > 0)

    def test_all_read_branches_use_actual_checkpoint_names_and_do_not_mutate(self):
        streams = self.random((2, 3, 3, 3072))
        original = streams.clone()
        for branch, read_key, norm_key in (
            ("attention", "attention_connection.reader.read_logit", "attention_norm.weight"),
            ("ffn", "ffn_connection.reader.read_logit", "ffn_norm.weight"),
            ("shortcut_moe", "shortcut_moe_reader.read_logit", "shortcut_moe_pre_norm.weight"),
        ):
            actual = read(streams, self.w, branch)
            expected = self.reference_read(streams, read_key, norm_key)
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertEqual(actual.shape, (2, 3, 3072))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(self.requests[-2:], [read_key, norm_key])
        torch.testing.assert_close(streams, original, rtol=0, atol=0)

    def test_read_factors_round_to_bf16_before_fp32_accumulation(self):
        streams = self.random((1, 2, 3, 3072))
        actual = read(streams, self.w)
        expected = self.reference_read(
            streams, "attention_connection.reader.read_logit", "attention_norm.weight"
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Keeping unrounded FP32 sigmoid factors changes this BF16 result.
        logits = self.weights["attention_connection.reader.read_logit"].float()
        mixed = (streams.float() * torch.sigmoid(logits).view(1, 1, 3, 1)).sum(dim=-2).bfloat16().float()
        normed = mixed * torch.rsqrt(mixed.square().mean(dim=-1, keepdim=True) + 1e-5)
        wrong = (normed * self.weights["attention_norm.weight"].float()).bfloat16()
        self.assertTrue(torch.any(actual != wrong))

    def test_fp32_stream_storage_and_mixed_dtype_norm_boundary(self):
        streams = torch.randn((1, 2, 3, 3072), generator=self.generator, dtype=torch.float32)
        actual = read(streams, self.w, "ffn")
        expected = self.reference_read(streams, "ffn_connection.reader.read_logit", "ffn_norm.weight")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        output = write(streams, self.random((1, 2, 3072)), self.w, "ffn")
        self.assertEqual(output.dtype, torch.float32)

    def test_write_uses_fp32_retention_and_updates_then_rounds_to_stream_dtype(self):
        streams = self.random((2, 3, 3, 3072))
        update = self.random((2, 3, 3072))
        saved = streams.clone()
        for branch in ("attention", "ffn"):
            result = write(streams, update, self.w, branch)
            prefix = f"{branch}_connection.writer."
            rates = 2 * torch.sigmoid(self.weights[prefix + "write_logit"].float())
            retention = 1 - 0.1 * torch.sigmoid(-self.weights[prefix + "discount.retention_logit"].float())
            # The product forming base is FP32, followed by fused update+base.
            base = streams.float() * retention.view(1, 1, 3, 1)
            expected = (
                (base.double() + update.double().unsqueeze(-2) * rates.double().view(1, 1, 3, 1))
                .float()
                .bfloat16()
            )
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            self.assertEqual(result.dtype, torch.bfloat16)
            self.assertEqual(
                self.requests[-2:], [prefix + "write_logit", prefix + "discount.retention_logit"]
            )
        torch.testing.assert_close(streams, saved, rtol=0, atol=0)

    def test_retention_sign_zero_forget_and_large_logits(self):
        streams = torch.ones((1, 1, 3, 3072), dtype=torch.bfloat16)
        zero = torch.zeros((1, 1, 3072), dtype=torch.bfloat16)
        self.weights["attention_connection.writer.discount.retention_logit"] = torch.tensor(
            [-30.0, 0.0, 30.0]
        )
        result = write(streams, zero, self.w)
        torch.testing.assert_close(result[0, 0, :, 0], torch.tensor([0.9, 0.95, 1.0], dtype=torch.bfloat16))
        torch.testing.assert_close(write(streams, zero, self.w, max_forget=0), streams, rtol=0, atol=0)

    def test_extra_update_combines_in_fp32_before_storage_rounding(self):
        streams = torch.zeros((1, 1, 3, 3072), dtype=torch.bfloat16)
        update = torch.ones((1, 1, 3072), dtype=torch.bfloat16)
        extra = torch.full_like(update, 1 / 256)
        self.weights["ffn_connection.writer.write_logit"] = torch.tensor(
            [0.0, 0.35, 1.0], dtype=torch.bfloat16
        )
        result = write(streams, update, self.w, "ffn", extra_update=extra)
        rates = 2 * torch.sigmoid(self.weights["ffn_connection.writer.write_logit"].float())
        expected = ((update.float() + extra.float()).unsqueeze(-2) * rates.view(1, 1, 3, 1)).bfloat16()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        prematurely_rounded = write(streams, update + extra, self.w, "ffn")
        self.assertTrue(torch.any(result != prematurely_rounded))

    def test_final_read_uses_global_names_and_final_norm(self):
        streams = self.random((1, 4, 3, 3072))
        result = final_read(streams, self.w)
        expected = self.reference_read(streams, "wide_residual_readout.read_logit", "norm.weight")
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        self.assertEqual(self.requests, ["wide_residual_readout.read_logit", "norm.weight"])

    def test_shapes_dtypes_branches_and_scalar_validation(self):
        streams = initialize(self.random((1, 2, 3072)))
        update = self.random((1, 2, 3072))
        for hidden in (
            torch.zeros(3072),
            torch.zeros((1, 2, 3071)),
            torch.zeros((1, 2, 3072), dtype=torch.int64),
        ):
            with self.assertRaises(ValueError):
                initialize(hidden)
        for branch in ("unknown", None, [], "shortcut_moe_connection"):
            with self.assertRaises(ValueError):
                read(streams, self.w, branch)
        with self.assertRaises(ValueError):
            write(streams, update, self.w, "shortcut_moe")
        for invalid in (streams.flatten(-2), streams[:, :, :2], streams.to(torch.float16)):
            with self.assertRaises(ValueError):
                read(invalid, self.w)
        with self.assertRaises(ValueError):
            write(streams, update[:, :1], self.w)
        with self.assertRaises(ValueError):
            write(streams, update, self.w, extra_update=update[:, :1])
        for eps in (0, -1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                read(streams, self.w, eps=eps)
        for forget in (-0.1, 1.1, True, float("nan")):
            with self.assertRaises(ValueError):
                write(streams, update, self.w, max_forget=forget)
        self.weights["attention_norm.weight"] = torch.zeros((3,))
        with self.assertRaises(ValueError):
            read(streams, self.w)

    def test_empty_sequence_keeps_shapes(self):
        streams = initialize(torch.empty((2, 0, 3072), dtype=torch.bfloat16))
        self.assertEqual(read(streams, self.w).shape, (2, 0, 3072))
        self.assertEqual(write(streams, torch.empty((2, 0, 3072)), self.w).shape, (2, 0, 3, 3072))


if __name__ == "__main__":
    unittest.main()
