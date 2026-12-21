"""Capture original-checkpoint inputs to the routed and shared branches."""
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F


@torch.inference_mode()
def capture(model: Path, lamq: Path, docs: list[str], output: Path):
    sys.path.insert(0, str(lamq))
    try:
        from runtime_cuda.mistral5 import arch
        from runtime_mlx.mistral5.tokenizer import Tekken
    finally:
        sys.path.pop(0)

    config = arch.Mistral5NanoConfig.from_params_json(model / "params.json")
    tokenizer = Tekken(model)
    token_lists = [
        [tokenizer.bos, *tokenizer.encode(doc)] for doc in docs
    ]
    index = json.loads((model / "consolidated.safetensors.index.json").read_bytes())
    weight_map = index["weight_map"]

    with ExitStack() as stack:
        shards = {
            name: stack.enter_context(safe_open(model / name, framework="pt", device="cpu"))
            for name in set(weight_map.values())
        }

        def tensor(name):
            return shards[weight_map[name]].get_tensor(name)

        # The checkpoint's scaled dense matrices are already stored as BF16.
        # The qscale keys identify projections with dynamic activation rounding.
        prefixes = tuple(f"layers.{i}." for i in range(8))
        dense = {
            name: tensor(name)
            for name in weight_map
            if name.startswith(prefixes) and ".experts." not in name
        }
        embeddings = tensor("tok_embeddings.weight")
        observed = {}

        def experts(prefix, x, ids):
            flat_ids = ids.flatten()
            flat_x = x.reshape(-1, x.size(-1))
            output = x.new_empty(flat_ids.numel(), x.size(-1))
            for expert in flat_ids.unique().tolist():
                slots = (flat_ids == expert).nonzero().flatten()
                hidden = flat_x[slots // ids.size(-1)]
                for matrix in ("w1", "w2"):
                    if config.mx_activations:
                        hidden = arch.fp8_round(hidden, 32)
                    name = f"{prefix}experts.{expert}.{matrix}.weight"
                    weight = tensor(name)
                    if weight.dtype == torch.uint8:
                        weight = arch.dequant_mxfp4(
                            weight, tensor(name + "_scale")
                        )
                    hidden = F.linear(hidden, weight.to(hidden.dtype))
                    if matrix == "w1":
                        hidden = arch.clamped_relu2(hidden, config.clamp, routed=True)
                output[slots] = hidden
            return output.reshape(*ids.shape, x.size(-1))

        class CapturingWeights(arch.Weights):
            def norm(self, x, name):
                value = super().norm(x, name)
                for layer in (5, 7):
                    if name == f"layers.{layer}.shortcut_moe_pre_norm":
                        observed[f"l{layer}.shortcut"] = value[0].float()
                return value

            def read(self, streams, prefix, branch):
                value = super().read(streams, prefix, branch)
                if branch == "ffn" and prefix in ("layers.5.", "layers.7."):
                    observed[f"l{prefix.split('.')[1]}.shared"] = value[0].float()
                    if prefix == "layers.7.":
                        raise PrefixComplete
                return value

        class PrefixComplete(Exception):
            pass

        weights = CapturingWeights(dense, config, experts=experts, mxfp8=True)
        blocks = [
            arch.DecoderBlock(weights, *block)
            for block in config.blocks
            if block[0] <= 7
        ]

        def prefill(tokens):
            observed.clear()
            state = arch.ModelState()
            indices = None
            x = embeddings[torch.tensor(tokens)][None]
            streams = x.unsqueeze(-2).repeat(1, 1, config.streams, 1)
            try:
                for block in blocks:
                    streams, indices = block(streams, state, indices)
            except PrefixComplete:
                pass
            if len(observed) != 4:
                raise RuntimeError(f"Missing prefix activations: {list(observed)}")
            for name, value in observed.items():
                if value.shape != (len(tokens), 3072) or not value.isfinite().all():
                    raise RuntimeError(f"Invalid activation {name}: {value.shape}")
            return dict(observed)

        old_threads = torch.get_num_threads()
        torch.set_num_threads(min(old_threads, 4))
        try:
            # Keep shapes identical while changing future tokens. For real
            # documents this tests both GDP recurrence and masked attention.
            probe = next((tokens[:8] for tokens in token_lists if len(tokens) >= 2), None)
            if probe is not None:
                midpoint = len(probe) // 2
                original = prefill(probe)
                changed = prefill(probe[:midpoint] + [
                    (token + 1) % config.vocab_size for token in probe[midpoint:]
                ])
                for name in original:
                    torch.testing.assert_close(
                        original[name][:midpoint], changed[name][:midpoint],
                        rtol=0, atol=0, msg=f"Future tokens changed {name}",
                    )

            for i, tokens in enumerate(token_lists):
                values = prefill(tokens)
                directory = output / str(i)
                directory.mkdir(parents=True, exist_ok=True)
                np.asarray(tokens, dtype="<i4").tofile(directory / "tokens.i32")
                for name, value in values.items():
                    value.numpy().astype("<f4", copy=False).tofile(directory / f"{name}.f32")
        finally:
            torch.set_num_threads(old_threads)
