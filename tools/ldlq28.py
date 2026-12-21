"""Build the frozen x4 Trellis/LDLQ candidate. Single writer, resume per expert."""
import ctypes
from contextlib import ExitStack
from datetime import datetime
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from amd_q2 import ROOT, MODEL, REV, mx, safe_open, SIZE
from capture28 import GPU, MOE, sha
from eval28 import digest, save
from lab7 import read
from lab7_data import _arrays, _flatten, CAPTURE_PINS
from p7 import Recipe
from p7_lab import calibration_mixture, build
from p7_journal import exclusive

RUN = ROOT/'results/runs/ldlq4096-x4-v1'
X4 = ROOT/'build/scale/x4'
LAB = ROOT/'results/lab7/ldlq4096-x4.json'
PIN = 'cee90af303ce4df6651dffd809241cbe3ea22ac8f31e4c77d41162f31e8f8c18'
INDEX = 'consolidated.safetensors.index.json'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def log(*args):
    print(datetime.now().isoformat(timespec='seconds'), *args, flush=True)


def calibration(layer):
    check(sha(X4/'capture.json') == CAPTURE_PINS[4], 'Capture changed')
    cap = read(X4/'capture.json')
    docs = read(X4/'cal.json')
    check(digest(docs) == cap['corpus'] and sha(X4/'sources.json') == cap['sources']
          and len(docs) == 36 and len(cap['batches']) == 2, 'Corpus changed')
    batches = []
    for j, pin in enumerate(cap['batches']):
        identity = dict(corpus=digest(docs[18*j:18*j+18]), engine=digest(cap['provenance']))
        folder = X4.parent/'traces'/digest(identity)
        stamp = folder/'capture.json'
        path = folder/f'{layer}.npz'
        check(sha(stamp) == pin and read(stamp)['identity'] == identity
              and sha(path) == read(stamp)['layers'][str(layer)], str(path))
        batches.append(_arrays(path, (18,384)))
    return _flatten(batches)


def audit(folder, identity, row):
    file = folder/'manifest.json'
    meta = read(file)
    bank = folder/'experts.bin'
    table = folder/'tables.bin'
    check(read(folder/'checksum.json') == dict(manifest=sha(file))
          and meta['identity'] == identity and meta['recipe'] == row['recipe']
          and meta['format'] == 'lab7-p7-v2' and meta['shapes'] == [[4096,768],[768,4096]]
          and meta['count'] == 512 and meta['seeds'] == [[0,0]]*512 and not meta['basis']
          and table.stat().st_size == 16384 and sha(table) == meta['tables'] == row['table_sha256']
          and bank.stat().st_size == SIZE*512 and sha(bank) == meta['bank']
          and sha(folder/'audit.json') == meta['audit']
          and len(read(folder/'audit.json')['experts']) == 512, str(folder))
    with bank.open('rb') as f:
        for i in range(512):
            scales = np.frombuffer(f.read(SIZE), np.uint8).reshape(2,-1)[:,786432:].view('<f2')
            check(np.isfinite(scales).all() and (scales > 0).all(), f'{bank} expert {i}')
    return dict(manifest=sha(file), sha256=meta['bank'], identity=identity, seconds=meta['seconds'])


def freeze():
    check(sha(LAB) == PIN, 'Wrong pilot')
    pilot = read(LAB)
    row = pilot['results'][1]
    check(digest(pilot['inputs']) == pilot['input_identity'] and digest(row['recipe']) == row['key']
          and pilot['inputs']['torch'] == str(torch.__version__)
          and torch.cuda.get_device_name(0) == GPU, 'Pilot mismatch')
    for name, pin in pilot['inputs']['scripts'].items():
        check(sha(ROOT/'tools'/name) == pin, name)
    control = read(X4/'manifest.json')
    check([b['layer'] for b in control['banks']] == list(MOE) and control['revision'] == REV, 'H64')
    config = dict(pilot=PIN, recipe=row['recipe'], model=read(ROOT/'results/domain/model_sha256.json'),
                  revision=REV, files={f:sha(MODEL/f) for f in (INDEX,'tekken.json','params.json')},
                  gpu=GPU, torch=str(torch.__version__), hip=torch.version.hip, python=sys.version,
                  capture=CAPTURE_PINS[4], h64=sha(X4/'manifest.json'), layers=list(MOE),
                  code=sha(ROOT/'tools/ldlq28.py'), bytes_per_layer=SIZE*512, table_bytes=16384,
                  objective='Mean full-vocab KL from MXFP4 vs H64 x4; report PPL, RTR, tasks and speed. '
                            'No superiority claim without functional margins. English only, 12500 per domain.')
    stamp = RUN/'freeze.json'
    if stamp.exists():
        check(read(stamp)['config'] == config, 'Run changed')
    else:
        def cmd(*args):
            return subprocess.check_output(args,cwd=ROOT).decode(errors='replace').strip()
        save(stamp, dict(config=config, start=datetime.now().isoformat(), commit=cmd('git','rev-parse','HEAD'),
                         status=cmd('git','status','--short'), diff=digest(cmd('git','diff','HEAD')),
                         driver=cmd('powershell','-NoProfile','-Command',
                                    'Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion'),
                         compiler=cmd('glslc','--version'), vulkan='Release', precision='FP32, FP16 scales'))
    return config, pilot, row, {b['layer']:b['sha256'] for b in control['banks']}


def convert(layer, files, index, control, recipe, work, identity):
    path = X4/f'layer{layer}.bin'
    check(sha(path) == control[layer], str(path))
    cal = calibration(layer)
    def weights(i):
        return tuple(mx(files,index,i,m,'cuda',layer) for m in (1,2))
    names = [f'layers.{layer}.routed_expert_{n}.weight' for n in ('norm','up_proj')]
    proj = tuple(files[index[k]].get_tensor(k).float() for k in names)
    mixture = calibration_mixture(cal,weights,path,proj,'cuda')
    build(work,cal,weights,recipe,'cuda',identity,checkpoint=RUN/'pending'/str(layer),mixture=mixture)


@torch.inference_mode()
def run():
    config, pilot, row, control = freeze()
    index = read(MODEL/INDEX)['weight_map']
    banks = {}
    with ExitStack() as stack:
        files = {}
        for name, pin in config['model'].items():
            log('Checking', name)
            check(sha(MODEL/name) == pin, name)
            files[name] = stack.enter_context(safe_open(MODEL/name,framework='pt',device='cpu'))
        for layer in [7]+[n for n in MOE if n != 7]:
            dest = RUN/f'layer{layer}'
            identity = pilot['input_identity'] if layer == 7 else digest(dict(layer=layer,config=config))
            log('Layer',layer,'start')
            start = time.monotonic()
            if not dest.exists():
                check(shutil.disk_usage(RUN).free > (6<<30), 'Low disk space')
                with tempfile.TemporaryDirectory(dir=RUN) as tmp:
                    work = dest.parent/tmp/'bank'
                    work.mkdir()
                    if layer == 7:
                        source = ROOT/'build/lab7/p7'/identity/row['key']
                        check(sha(source/'manifest.json') == row['manifest'], 'Pilot manifest')
                        for name in ('manifest.json','audit.json','checksum.json','tables.bin','experts.bin'):
                            shutil.copyfile(source/name, work/name)
                    else:
                        convert(layer,files,index,control,Recipe.parse(row['recipe']),work,identity)
                    info = audit(work,identity,row)
                    work.rename(dest)
            else:
                info = audit(dest,identity,row)
            if layer == 7:
                check(info['manifest'] == row['manifest'] and info['sha256'] == row['bank_sha256'], 'Pilot bank')
            banks[layer] = dict(layer=layer, **info)
            save(RUN/'progress.json',list(banks.values()))
            log('Verified',layer,len(banks),'/ 28. Wall seconds',round(time.monotonic()-start,1))
            torch.cuda.empty_cache()
    save(RUN/'model.json', dict(config=config, table=row['table_sha256'],banks=[banks[n] for n in MOE]))
    log('Ready',sha(RUN/'model.json'))


if __name__ == '__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    with exclusive(RUN):
        if sys.platform == 'win32':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        run()
