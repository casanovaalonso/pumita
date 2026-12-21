"""Re-estimate group scales against the calibration activations without changing codes."""
import argparse
import json
from pathlib import Path
import re
import shutil
import numpy as np
import torch
from safetensors import safe_open
from qwen3_ldlq import refit
from qwen3_trellis import gguf, levels


def main(folder, calibration, source, output):
    if output.exists():
        raise FileExistsError(output)
    tmp = output.with_suffix('.gguf.partial')
    if tmp.resolve() == source.resolve():
        raise ValueError('Refit needs a separate file')
    shutil.copyfile(source,tmp)
    ratios = update(folder, calibration, tmp)
    tmp.rename(output)
    output.with_suffix('.json').write_text(json.dumps(ratios,indent=2))


def update(folder, calibration, path):
    index = json.loads((folder/'model.safetensors.index.json').read_text())['weight_map']
    reader = gguf.GGUFReader(path,mode='r+')
    field = reader.fields['trellis.encoder']
    assert field.contents() == 'h64-beam4-ldlq'
    field.parts[field.data[0]][:] = np.frombuffer(b'h64-ldlq-refit',dtype='u1')
    table = torch.from_numpy(levels()).to('cuda')
    previous = None
    ratios = {}
    for t in reader.tensors:
        match = re.fullmatch(r'blk\.(\d+)\.ffn_(gate|up|down)\.weight',t.name)
        if not match:
            continue
        assert t.tensor_type == gguf.GGMLQuantizationType.TRELLIS2
        layer,proj = match.groups()
        side = 'down' if proj=='down' else 'up'
        name = calibration/f'{layer}-{side}.npy'
        if name != previous:
            gram = torch.from_numpy(np.load(name)).to('cuda')
            gram.diagonal().add_(.05*gram.diagonal().mean())
            previous = name
        key = f'model.layers.{layer}.mlp.{proj}_proj.weight'
        with safe_open(folder/index[key],framework='pt',device='cpu') as sf:
            weight = sf.get_tensor(key).float().numpy()
            data,ratio = refit(weight,t.data,gram,table)
        if not (0 <= ratio <= 1.000001):
            raise RuntimeError(f'Invalid error ratio {ratio}')
        t.data[:] = data
        ratios[t.name] = ratio
        print(t.name,round(ratio,5),flush=True)
    assert len(ratios) == 108
    reader.data.flush()
    return ratios


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','calibration','source','output'):
        parser.add_argument(name,type=Path)
    main(**vars(parser.parse_args()))
