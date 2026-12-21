import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

FIELDS = 'mode,queues,hits,overlap,target_ms,wg,subgroup,run,iter,bytes,wall_ms,wait_ms,pack_ms,router_ms,down_ms,shared_ms,delay_ms,rotate_ms,gemv_ms,act_ms,mix_ms,dma_ms,ram_bytes,vram_bytes,error,path,host_copy_bytes,order'.split(',')


def percentile(values, p):
    values = sorted(values)
    pos = (len(values) - 1) * p
    lo = int(pos)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (pos - lo)


def load(layer):
    groups = defaultdict(list)
    filename = Path('results') / f'direct{layer}.csv'
    with filename.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f'{filename}: invalid header')
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None or v == '' for v in row.values()):
                raise ValueError(f'{filename}:{line}: incomplete row')
            for field in FIELDS:
                if field in ('mode', 'path'):
                    continue
                try:
                    value = float(row[field])
                except ValueError:
                    raise ValueError(f'{filename}:{line}: {field} invalid') from None
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'{filename}:{line}: {field} invalid')
                row[field] = value
            for field in ('queues', 'hits', 'overlap', 'wg', 'subgroup', 'run', 'iter', 'bytes', 'ram_bytes', 'vram_bytes', 'host_copy_bytes', 'order'):
                if not row[field].is_integer():
                    raise ValueError(f'{filename}:{line}: {field} noninteger')
                row[field] = int(row[field])
            if (row['mode'] != 'real' or row['queues'] not in (1, 2)
                    or row['hits'] not in (0, 2, 5, 8, 10) or row['overlap'] != 1
                    or row['target_ms'] != 0 or row['delay_ms'] != 0
                    or row['wg'] != 128 or row['subgroup'] != 1
                    or row['path'] not in ('staged', 'direct')
                    or row['run'] not in (1, 2, 3, 4) or row['iter'] not in range(1, 1001)):
                raise ValueError(f'{filename}:{line}: unexpected configuration')
            expected_order = 1 if (row['path'] == 'staged') == (row['run'] in (1, 4)) else 2
            if (row['order'] != expected_order
                    or row['bytes'] != (10 - row['hits']) * {5: 1582592, 7: 1779200}[layer]
                    or row['host_copy_bytes'] != (row['bytes'] if row['path'] == 'staged' else 0)
                    or bool(row['dma_ms']) != bool(row['bytes'])
                    or (not row['bytes'] and row['pack_ms'])
                    or row['error'] > 1e-3 or row['wall_ms'] <= 0):
                raise ValueError(f'{filename}:{line}: inconsistent data')
            groups[row['queues'], row['hits'], row['path']].append(row)
    expected_keys = {(q, h, p) for q in (1, 2) for h in (0, 2, 5, 8, 10) for p in ('staged', 'direct')}
    expected_rows = {(r, i) for r in range(1, 5) for i in range(1, 1001)}
    if set(groups) != expected_keys:
        raise ValueError(f'{filename}: incomplete or unexpected matrix')
    for key, rows in groups.items():
        if len(rows) != 4000 or {(r['run'], r['iter']) for r in rows} != expected_rows:
            raise ValueError(f'{filename}: incomplete or duplicate run {key}')
    return groups


def report(layer, groups):
    print(f'## Layer {layer}\n')
    print('Four runs of 1,000 iterations per path. Percentiles use all 4,000 measurements. '
          'Savings equal the staged median minus the direct median per run.\n')
    print('| Queues | Hits | Path | p50 wall ms | p95 wall ms | > 2.14 ms | p50 pack ms | p50 DMA ms |')
    print('|---|---|---|---|---|---|---|---|')
    for q in (1, 2):
        for h in (0, 2, 5, 8, 10):
            for p in ('staged', 'direct'):
                rows = groups[q, h, p]
                walls = [r['wall_ms'] for r in rows]
                print(f"| {q} | {h} | {p} | {median(walls):.4f} | {percentile(walls, .95):.4f} | {sum(x > 2.14 for x in walls)} / {len(walls)} | {median(r['pack_ms'] for r in rows):.4f} | {median(r['dma_ms'] for r in rows):.4f} |")
    print('\n| Queues | Hits | Savings p50 ms | Savings p50 % | Median differences per run in ms (1, 2, 3, 4) |')
    print('|---|---|---|---|---|')
    for q in (1, 2):
        for h in (0, 2, 5, 8, 10):
            s, d = (groups[q, h, p] for p in ('staged', 'direct'))
            sm, dm = median(r['wall_ms'] for r in s), median(r['wall_ms'] for r in d)
            diffs = [median(r['wall_ms'] for r in s if r['run'] == run) - median(r['wall_ms'] for r in d if r['run'] == run) for run in range(1, 5)]
            print(f"| {q} | {h} | {sm-dm:.4f} | {(sm-dm)/sm*100:.2f} | {', '.join(f'{x:.4f}' for x in diffs)} |")
    print()


if __name__ == '__main__':
    try:
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')
        data = {layer: load(layer) for layer in (5, 7)}
        for layer, groups in data.items():
            report(layer, groups)
    except (ValueError, OSError, csv.Error) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
