import csv
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ['layer','doc','pos','token','run','policy','hits','bytes','host_copy_bytes','wall_ms','wait_ms','pack_ms','dma_ms','ids']

def percentile(values, p):
    values = sorted(values)
    x = (len(values)-1)*p
    lo = int(x)
    hi = min(lo+1, len(values)-1)
    return values[lo] + (values[hi]-values[lo])*(x-lo)

def read(layer):
    path = ROOT / 'results' / f'reuse{layer}.csv'
    rows = {}
    last = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f'{path}: unexpected columns: {reader.fieldnames}')
        for line, r in enumerate(reader, 2):
            for k in ('layer','doc','pos','token','run','hits','bytes','host_copy_bytes'):
                r[k] = int(r[k])
            for k in ('wall_ms','wait_ms','pack_ms','dma_ms'):
                r[k] = float(r[k])
                if not math.isfinite(r[k]) or r[k] < 0:
                    raise ValueError(f'{path}:{line}: invalid time')
            r['ids'] = tuple(map(int, r['ids'].split()))
            if (not all(0 <= i < 512 for i in r['ids']) or r['wall_ms'] <= 0
                    or r['bytes'] != (10-r['hits'])*{5:1582592,7:1779200}[layer]
                    or bool(r['bytes']) != bool(r['dma_ms'])):
                raise ValueError(f'{path}:{line}: invalid transfer or expert')
            key = (r['doc'], r['pos'], r['run'], r['policy'])
            stream = (r['doc'], r['run'], r['policy'])
            if key in rows or r['pos'] != last.get(stream, -1)+1:
                raise ValueError(f'{path}:{line}: duplicate or out of order {key}')
            if r['layer'] != layer or r['doc'] not in range(8) or r['pos'] not in range(385) or r['run'] not in range(1,5) or r['policy'] not in ('natural','cold') or len(r['ids']) != 10 or len(set(r['ids'])) != 10 or r['host_copy_bytes'] != 0:
                raise ValueError(f'{path}:{line}: invalid values or nonzero host copy')
            last[stream] = r['pos']
            rows[key] = r
    if len(rows) != 8*385*4*2 or any(v != 384 for v in last.values()):
        raise ValueError(f'{path}: missing rows or incomplete documents')
    for doc in range(8):
        for pos in range(385):
            ref = rows[doc,pos,1,'natural']
            prev = rows[doc,pos-1,1,'natural'] if pos else None
            overlap = len(set(ref['ids']) & set(prev['ids'])) if prev else 0
            for run in range(1,5):
                for policy in ('natural','cold'):
                    r = rows[doc,pos,run,policy]
                    if r['ids'] != ref['ids'] or r['token'] != ref['token']:
                        raise ValueError(f'{path}: inconsistent IDs or token at {doc}, {pos}')
                    if r['hits'] != (overlap if policy == 'natural' else 0):
                        raise ValueError(f'{path}: incorrect hits at {doc}, {pos}, {run}, {policy}')
                    if r['bytes'] != rows[doc,pos,1,policy]['bytes']:
                        raise ValueError(f'{path}: inconsistent byte counts at {doc}, {pos}, {policy}')
    return rows

def report(layer, rows):
    print(f'\n## Layer {layer}\n')
    print('Verified coverage, order, repeated IDs and absence of intermediate weight copies.\n')
    print('### Reuse per group (one observation per token, excluding replicates and BOS)\n')
    print('| Group | Tokens | Mean hits | Reuse | ≥2 hits | Unique experts | Savings MB |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for label, docs in [('Code', range(4)), ('Documents', range(4,8)), ('Total', range(8))]:
        rs = [rows[d,p,1,'natural'] for d in docs for p in range(1,385)]
        savings = sum(rows[d,p,1,'cold']['bytes']-rows[d,p,1,'natural']['bytes'] for d in docs for p in range(1,385))
        print(f"| {label} | {len(rs)} | {statistics.mean(r['hits'] for r in rs):.3f} | {sum(r['hits'] for r in rs)/len(rs)/10:.2%} | {sum(r['hits'] >= 2 for r in rs)/len(rs):.2%} | {len(set(x for r in rs for x in r['ids']))} | {savings/1e6:.3f} |")
    counts = Counter(rows[d,p,1,'natural']['hits'] for d in range(8) for p in range(1,385))
    print('\n### Hit distribution\n\n| Hits | Tokens | Percentage |\n|---:|---:|---:|')
    for h in range(11):
        print(f'| {h} | {counts[h]} | {counts[h]/(8*384):.2%} |')
    print('\n### Latency by policy (all replicates excluding BOS)\n\n| Policy | p50 ms | p95 ms | >2.14 ms |\n|---|---:|---:|---:|')
    for policy in ('natural','cold'):
        v = [r['wall_ms'] for (d,p,run,pol),r in rows.items() if p and pol == policy]
        print(f'| {policy} | {percentile(v,.5):.3f} | {percentile(v,.95):.3f} | {sum(x>2.14 for x in v)/len(v):.2%} |')

def main():
    print('## Reuse tables\n')
    print('The rate divides hits by ten selections per token. Savings use decimal MB. The transition from BOS counts, but BOS itself is excluded. Percentiles use linear interpolation.')
    for layer in (5,7):
        report(layer, read(layer))

if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    try:
        main()
    except (ValueError, OSError) as exc:
        print(f'Validation error: {exc}', file=sys.stderr)
        sys.exit(1)
