"""Sequential CPU FP32 oracle against the original local checkpoint."""
import argparse
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ids', required=True, help='Comma-separated token IDs')
    p.add_argument('--mxfp8', action='store_true')
    p.add_argument('--rtr28', action='store_true', help='Use the pinned routed expert banks for every MoE')
    p.add_argument('--out', type=Path, default=Path('build/oracle'))
    p.add_argument('--model', type=Path, default=Path.home() / 'Documents/models/NemoChonk-Nano-95B-A7B-Preview')
    p.add_argument('--lamq', type=Path, default=Path(os.environ.get('LAMQ_AUDIT', str(Path(tempfile.gettempdir()) / 'lamq-audit'))))
    args = p.parse_args()
    ids = [int(x) for x in args.ids.split(',')]
    torch.set_num_threads(5)
    sys.path.insert(0, str(args.lamq))
    from runtime_cuda.mistral5 import arch
    config = replace(arch.Mistral5NanoConfig.from_params_json(args.model / 'params.json'), mx_activations=args.mxfp8, fp8_kv=True)
    index = json.loads((args.model / 'consolidated.safetensors.index.json').read_text())['weight_map']
    with ExitStack() as stack, torch.inference_mode():
        shards = {name: stack.enter_context(safe_open(args.model / name, framework='pt', device='cpu')) for name in set(index.values())}
        if args.rtr28:
            from runtime_cuda.mistral5 import codecs
            root = Path(__file__).resolve().parents[1]
            pinned = root/'refs/hf-pinned'
            manifest = json.loads((pinned/'manifest.json').read_text())
            tables = torch.load(pinned/'codebooks.pt',map_location='cpu',weights_only=True)
            banks = {}
            for layer in config.moe_indices:
                folder = root/'data'/(f'l{layer}' if layer in (5,7) else 'rtr28')
                file = stack.enter_context((folder/f'experts_layer_{layer:02}.bin').open('rb'))
                rate = manifest['layers'][str(layer)]['rate']
                banks[f'layers.{layer}.'] = (file, rate, codecs.expert_bytes(768,4096,rate))
        class LazyWeights(Mapping):
            def __getitem__(self, key):
                return shards[index[key]].get_tensor(key)
            def __iter__(self):
                return iter(index)
            def __len__(self):
                return len(index)
            def __contains__(self, key):
                return key in index
        tensors = LazyWeights()
        def experts(prefix, x, ids):
            flat_ids = ids.flatten()
            flat_x = x.reshape(-1, x.size(-1))
            output = x.new_empty(flat_ids.numel(), x.size(-1))
            for expert in flat_ids.unique().tolist():
                slots = (flat_ids == expert).nonzero().flatten()
                hidden = flat_x[slots // ids.size(-1)]
                if args.rtr28:
                    file, rate, size = banks[prefix]
                    file.seek(expert*size)
                    record = torch.frombuffer(bytearray(file.read(size)),dtype=torch.uint8)[None]
                    # The upstream decoder reconstructs the unrotated matrix, independent of GPU RHT.
                    for step, weight in enumerate(codecs.decode_batch(record,768,4096,rate,table=tables[rate])):
                        hidden = F.linear(hidden, weight[0])
                        if step == 0:
                            hidden = arch.clamped_relu2(hidden, config.clamp, routed=True)
                    output[slots] = hidden
                    continue
                for matrix in ('w1', 'w2'):
                    if config.mx_activations:
                        hidden = arch.fp8_round(hidden, 32)
                    name = f'{prefix}experts.{expert}.{matrix}.weight'
                    weight = tensors[name]
                    if weight.dtype == torch.uint8:
                        weight = arch.dequant_mxfp4(weight, tensors[name + '_scale'])
                    hidden = F.linear(hidden, weight.to(hidden.dtype))
                    if matrix == 'w1':
                        hidden = arch.clamped_relu2(hidden, config.clamp, routed=True)
                output[slots] = hidden
            return output.reshape(*ids.shape, x.size(-1))
        model = arch.Mistral5NanoModel(config, tensors, experts=experts, dtype=torch.float32, mxfp8=args.mxfp8)
        state = arch.ModelState()
        for position, token in enumerate(ids):
            directory = args.out / str(position)
            directory.mkdir(parents=True, exist_ok=True)
            hooks = []
            for block in model.blocks:
                def save(module, inputs, output, directory=directory):
                    output[0].detach().cpu().contiguous().numpy().astype('<f4', copy=False).tofile(directory / f'block{module.i}.f32')
                hooks.append(block.register_forward_hook(save))
            try:
                logits, state = model.decode([token], state)
                logits.detach().cpu().contiguous().numpy().astype('<f4', copy=False).tofile(directory / 'logits.f32')
            finally:
                for hook in hooks:
                    hook.remove()
            print(f'token {position}: {token}', flush=True)


if __name__ == '__main__':
    main()
