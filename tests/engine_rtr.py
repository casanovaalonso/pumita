"""Run the new fused RTR path against isolated CPU expert outputs for both rates."""
import sys
from pathlib import Path
import numpy as np
import argparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from vk_engine import Engine, ROOT


def check(engine, layer, case):
    folder = ROOT/'build'/('t4-verified' if layer == 5 else 'l7-verified')/'fp32'/case
    if layer == 5:
        folder /= 'routed'
        paths = sorted((folder/'experts').iterdir())
        ids = np.array([int(p.name.split('_')[1]) for p in paths],dtype='<u4')
        expected = np.concatenate([np.fromfile(p/'w2','<f4') for p in paths])
    else:
        ids = np.fromfile(folder/'ids','<u4')
        expected = np.fromfile(folder/'w2','<f4')
    route = ids.tobytes() + (folder/'coefficients').read_bytes() + bytes(4)
    for offset, raw in [(engine.ids,route),(engine.latent,(folder/'latent').read_bytes())]:
        engine.dev.up[:len(raw)] = raw
        engine.dev.send(offset,len(raw))
    engine.experts(layer,f'layers.{layer}.')
    result = engine.dev.read(engine.exout,7680)
    error = np.linalg.norm(result-expected)/max(np.linalg.norm(expected),1e-12)
    if not np.isfinite(error) or error > 1e-4:
        raise AssertionError((layer,case,error))
    print(layer,case,float(error))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=Path.home()/'Documents/models/NemoChonk-Nano-95B-A7B-Preview')
    p.add_argument('--gpu',default='AMD Radeon RX 9070 XT')
    args = p.parse_args()
    with Engine(args.model,args.gpu,1,True,True) as engine:
        for i in (5,7):
            for case in ('seed42','seed43','seed44','impulse','saturation','zeros'):
                check(engine,i,case)
