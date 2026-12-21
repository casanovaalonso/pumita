"""Validate both real matrices on 10 experts per MoE with independent CPU unpacking."""
import json
import mmap
from check_amd_q2 import gpu_check
from capture28 import destination, MOE, sha
from h64_28 import write_json


def main(directory=None):
    OUT=destination() if directory is None else directory
    report={}
    info=json.loads((OUT/'manifest.json').read_bytes())
    if [r['layer'] for r in info['banks']]!=list(MOE):
        raise ValueError('Coverage')
    for r in info['banks']:
        i=r['layer']
        path=OUT/f'layer{i}.bin'
        if sha(path)!=r['sha256']:
            raise ValueError(path)
        with path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
            errors=gpu_check(data,True)
        report[i]=dict(maximum=max(errors),comparisons=len(errors))
        print(i,report[i],flush=True)
    write_json(OUT/'parity.json',dict(manifest=sha(OUT/'manifest.json'),layers=report))


if __name__=='__main__':
    main()
