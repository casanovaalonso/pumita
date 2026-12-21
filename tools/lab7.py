"""Layer 7 screening on a fixed, held-out set of original MoE routes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from amd_q2 import ROOT, REV, SIZE, torch
from capture28 import GPU, sha
from eval28 import digest, save
from p1 import Search


def read(path):
    return json.loads(path.read_bytes())


def variants(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected a nonempty JSON list of P1 configurations')
    result = [Search()]
    for row in rows:
        if not isinstance(row, dict) or type(row.get('router', False)) is not bool:
            raise ValueError('Expected a configuration object and boolean router')
        item = Search(**row)
        if item not in result:
            result.append(item)
    return result


def control(folder, factor):
    manifests = {
        4: '2334f050b7ab091cd391b6a86e6e7d352396cf3d4ead57972866af73a2350026',
        16: '3210f015ff00a38a8520cea886b378d0777973891755a425fdeb63ce7dca270c',
    }
    if sha(folder/'manifest.json') != manifests[factor]:
        raise ValueError('Frozen control manifest changed')
    meta = read(folder/'manifest.json')
    entry, = [b for b in meta['banks'] if b['layer'] == 7]
    bank = folder/'layer7.bin'
    if (meta['format'] != 'h64-v1' or meta['steps'] != 4 or meta['revision'] != REV
            or meta['positions'] != 3456*factor or meta['capture'] != sha(folder/'capture.json')
            or meta['shards'] != read(ROOT/'results/domain/model_sha256.json')
            or bank.stat().st_size != 512*SIZE or sha(bank) != entry['sha256']):
        raise ValueError('Invalid frozen H64 control')
    return entry['sha256']


def ranking(rows):
    baseline, = [r for r in rows if r['search'] == asdict(Search())]
    error = baseline['metrics']['relative_l2']
    if error <= 0:
        raise ValueError('Cannot rank against a zero-error control')
    return sorted([dict(r, improvement_pct=100*(1-r['metrics']['relative_l2']/error))
                   for r in rows], key=lambda r: -r['improvement_pct'])


def reference(folder, dev, weights, device):
    from lab7_score import mix
    path = folder/'reference.npy'
    stamp = folder/'reference.json'
    if stamp.exists():
        if read(stamp) != dict(key=folder.name, sha256=sha(path)):
            raise ValueError('Changed reference')
        return torch.from_numpy(np.load(path, allow_pickle=False))
    result = mix(dev, weights, device, packed=False)
    np.save(path, result.numpy(), allow_pickle=False)
    save(stamp, dict(key=folder.name, sha256=sha(path)))
    return result


def trial(folder, search, cal, dev, docs, weights, device, ref, expected):
    from lab7_bank import build, packed_bank
    from lab7_score import mix, metrics
    path = folder/(search.label+'.json')
    if path.exists():
        record = read(path)
        row = record['row']
        if (row['search'] != asdict(search) or row['key'] != folder.name
                or digest(row) != record['digest']):
            raise ValueError('Changed trial record')
    else:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            bank = Path(tmp)/'layer7.bin'
            stats = build(bank, cal, weights, search, device)
            checksum = sha(bank)
            if search == Search() and checksum != expected:
                raise ValueError('Rebuilt baseline differs from frozen H64 bytes')
            start = time.perf_counter()
            with packed_bank(bank, device) as decoded:
                out = mix(dev, decoded, device, packed=True)
            row = dict(key=folder.name, label=search.label, search=asdict(search),
                       sha256=checksum, build=stats, eval_seconds=time.perf_counter()-start,
                       metrics=metrics(ref, out, docs))
            save(path, dict(row=row, digest=digest(row)))
    if search == Search() and row['sha256'] != expected:
        raise ValueError('Cached baseline differs from frozen H64 bytes')
    return row


@torch.inference_mode()
def run(factor, searches):
    from lab7_bank import originals
    from lab7_data import load
    cache = ROOT/'build/lab7'
    cache.mkdir(parents=True, exist_ok=True)
    device = 'cuda'
    if torch.cuda.get_device_name(0) != GPU:
        raise ValueError('Expected the same GPU as the frozen control')
    source = ROOT/'build/scale'/f'x{factor}'
    expected = control(source, factor)
    print('Verifying checkpoint and loading layer 7', flush=True)
    with originals(ROOT, device) as weights:
        cal, dev, docs, traces = load(ROOT, factor, cache)
        scripts = [*ROOT.glob('tools/lab7*.py'), *ROOT.glob('tools/p1*.py'),
                   ROOT/'tools/amd_q2.py', ROOT/'tools/eval28.py']
        identity = dict(layer=7, factor=factor, traces=traces, torch=str(torch.__version__),
                        device=GPU, control=expected, manifest=sha(source/'manifest.json'),
                        scripts={p.name:sha(p) for p in scripts})
        folder = cache/digest(identity)
        folder.mkdir(exist_ok=True)
        save(folder/'inputs.json', identity)
        ref = reference(folder, dev, weights, device)
        rows = []
        for search in searches:
            print('Evaluating', search.label, flush=True)
            row = trial(folder, search, cal, dev, docs, weights, device, ref, expected)
            rows.append(row)
            print(search.label, row['metrics']['relative_l2'], flush=True)
        report = dict(layer=7, factor=factor, cal_tokens=len(cal[0]), dev_tokens=len(dev[0]),
                      documents=len(docs), control=expected, ranking=ranking(rows))
        output = folder/('ranking-'+digest([asdict(s) for s in searches])[:16]+'.json')
        save(output, report)
        print(output)
        for row in report['ranking']:
            print(row['label'], f"{row['improvement_pct']:+.3f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--factor', type=int, choices=[4, 16], default=4)
    parser.add_argument('--matrix', type=Path, help='JSON list of Search keyword objects')
    args = parser.parse_args()
    run(args.factor, variants(read(args.matrix) if args.matrix else [{}, {'router':True}]))
