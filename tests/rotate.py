"""Compare Vulkan rotations with the LAMQ CPU reference."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PAIRS = ((768, 0), (4096, 0), (3072, 4189132692), (4096, 970585288))


def main():
    if len(sys.argv) != 6:
        raise SystemExit('usage: rotate.py EXE GPU BUILD REF LAMQ')
    exe, gpu, build, ref, lamq = sys.argv[1:]
    sys.path.insert(0, lamq)
    from runtime_cuda.mistral5 import codecs

    build = Path(build)
    build.mkdir(parents=True, exist_ok=True)
    index = json.loads((Path(ref) / 'rotations' / 'index.json').read_text(encoding='utf-8'))
    available = {(e['dim'], e['seed']) for e in index['entries']}
    failures = 0
    saved = False
    with tempfile.TemporaryDirectory() as temp:
        inp, out = Path(temp) / 'input.bin', Path(temp) / 'output.bin'
        for n, seed in PAIRS:
            if (n, seed) not in available:
                raise ValueError(f'missing rotation factors: {n}/{seed}')
            impulse = torch.zeros(n); impulse[n // 3] = 1
            impulse_zero = torch.zeros(n); impulse_zero[0] = 1
            generator = torch.Generator().manual_seed(1234)
            cases = [('impulse', impulse), ('impulse_zero', impulse_zero),
                     ('random', torch.randn(n, generator=generator)), ('zero', torch.zeros(n))]
            for name, x in cases:
                expected = codecs.rotate(x, seed=seed).detach().cpu().numpy().astype('<f4')
                inp.write_bytes(x.numpy().astype('<f4').tobytes())
                out.unlink(missing_ok=True)
                result = subprocess.run([exe, gpu, str(build), ref, 'rotate', str(n), str(seed), str(inp), str(out)],
                                        capture_output=True, text=True, errors='replace')
                log = result.stdout + '\n' + result.stderr
                raw = out.read_bytes() if out.exists() else b''
                got = np.frombuffer(raw, dtype='<f4') if len(raw) % 4 == 0 else np.array([])
                valid = (result.returncode == 0 and 'VULKAN ERROR' not in log.upper()
                         and got.size == n and np.isfinite(got).all() and np.isfinite(expected).all())
                metric = float('inf')
                if valid:
                    delta = got.astype(np.float64) - expected.astype(np.float64)
                    norm = np.linalg.norm(expected.astype(np.float64))
                    metric = float(np.linalg.norm(delta) / norm) if norm else float(np.max(np.abs(delta)))
                    valid = metric <= (1e-5 if norm else 1e-6)
                print(f'{n}/{seed} {name}: {"PASS" if valid else "FAIL"} error={metric:.9g}', flush=True)
                if not valid:
                    failures += 1
                    print(log, flush=True)
                    if not saved:
                        target = build / 'rotate_first_failure'
                        target.mkdir(exist_ok=True)
                        (target / 'input.f32.bin').write_bytes(inp.read_bytes())
                        (target / 'expected.f32.bin').write_bytes(expected.tobytes())
                        (target / 'output.f32.bin').write_bytes(raw)
                        (target / 'details.txt').write_text(f'n={n} seed={seed} case={name} returncode={result.returncode} error={metric}\n{log}', encoding='utf-8')
                        saved = True
    return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())
