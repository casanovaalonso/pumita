"""Compare every residual stream and head for a fixed number of input tokens."""
import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from vk_engine import BLOCKS


def compare(reference, candidate, steps):
    for pos in range(steps):
        errors = {}
        for name in [f'block{i}' for i,_,_ in BLOCKS] + ['logits']:
            a,b = [np.fromfile(root/str(pos)/(name+'.f32'),'<f4').astype('d') for root in (reference,candidate)]
            if a.size != (262144 if name=='logits' else 9216) or a.shape != b.shape:
                raise ValueError(f'Bad shape {pos}/{name}')
            error = np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12)
            if not np.isfinite(error) or error > 0.001:
                raise ValueError(f'{pos}/{name} relative L2 {error}')
            errors[name] = error
        if a.argmax() != b.argmax():
            raise ValueError(f'Next token mismatch at {pos}')
        head = errors.pop('logits')
        print(f'{pos} blocks={len(errors)} worst={max(errors,key=errors.get)} '
              f'relative_L2={max(errors.values()):.6g} logits={head:.6g} top1={a.argmax()}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('reference',type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('--steps',type=int,default=2)
    args = p.parse_args()
    if args.steps < 1:
        p.error('steps must be positive')
    compare(args.reference,args.candidate,args.steps)
