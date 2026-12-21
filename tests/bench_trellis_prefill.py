"""Replay a resident Nano layer with real inputs and top-10 IDs on Vulkan."""
import ctypes as C
from pathlib import Path
import sys
import json
import numpy as np
from trellis_cache_graph import ROOT, P, I, bind, gguf, replay


def main(lib, reference, save, decode=False):
    base = C.CDLL(str(lib/'ggml-base.dll'))
    vk = C.CDLL(str(lib/'ggml-vulkan.dll'))
    name = C.create_string_buffer(256)
    for i in range(bind(vk, 'ggml_backend_vk_get_device_count', I)()):
        bind(vk, 'ggml_backend_vk_get_device_description', None,I,P,C.c_size_t)(i,name,len(name))
        if b'RX 9070 XT' in name.value:
            break
    else:
        raise RuntimeError('No RX 9070 XT')
    dev = bind(vk,'ggml_backend_vk_init',P,C.c_size_t)(i)
    if not dev:
        raise RuntimeError('Vulkan init')
    try:
        folder = ROOT/'build/trellis2-amd'
        entry = next(r for r in json.loads((folder/'trellis2-index.json').read_bytes()) if r['layer']==7)
        reader = gguf.GGUFReader(folder/entry['file'])
        data = {t.name:t.data for t in reader.tensors}
        weights = [data[f'blk.4.ffn_{step}_exps.weight'].ctypes.data for step in ('up','down')]
        trace = sorted((ROOT/'build/scale/traces').glob('*/7.npz'))[0]
        with np.load(trace) as z:
            ids, x = z['ids'].reshape(-1,10), z['z'].reshape(-1,768)
        report = dict(trace=trace.parent.name,bank=entry['sha256'])
        sizes = (384,) if decode else (128,205,384,1024,1792)
        for n in sizes:
            samples = []
            mode = 'step_samples' if decode else 'batch_samples'
            y = replay(base,dev,weights,ids[:n],x[:n],512,4,**{mode:samples})
            path = reference/(f'decode-{n}.npy' if decode else f'{n}.npy')
            if save:
                np.save(path,y)
            ref = np.load(path)
            error = float(np.linalg.norm(y-ref)/np.linalg.norm(ref))
            print(n, np.median(samples), error,flush=True)
            assert error < (1e-5 if decode else .002)
            report[n] = dict(samples_ms=samples,relative_l2=error,identical=np.array_equal(ref,y))
        return report
    finally:
        bind(base,'ggml_backend_free',None,P)(dev)


if __name__ == '__main__':
    dest = Path(sys.argv[2])
    dest.write_text(json.dumps(main(Path(sys.argv[1]).resolve(),dest.parent,'--save' in sys.argv,
                                    '--decode' in sys.argv),indent=2))

