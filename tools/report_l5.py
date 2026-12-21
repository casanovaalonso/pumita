import argparse
import csv
import math
import sys
from collections import defaultdict

FIELDS = 'mode,queues,hits,overlap,target_ms,wg,subgroup,run,iter,bytes,wall_ms,wait_ms,pack_ms,router_ms,down_ms,shared_ms,delay_ms,rotate_ms,gemv_ms,act_ms,mix_ms,dma_ms,ram_bytes,vram_bytes,error'.split(',')
KEY = ('mode', 'queues', 'hits', 'overlap', 'target_ms', 'wg', 'subgroup')
TIMES = 'wait_ms pack_ms router_ms down_ms shared_ms delay_ms rotate_ms gemv_ms act_ms mix_ms dma_ms'.split()


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def report(path, layer=5):
    record_bytes = {5: 1582592, 7: 1779200}[layer]
    groups = defaultdict(list)
    with open(path, encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError('Invalid CSV header')
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None or value == '' for value in row.values()):
                raise ValueError(f'Incomplete row {line}')
            for name in FIELDS[1:]:
                row[name] = float(row[name])
                if not math.isfinite(row[name]) or row[name] < 0:
                    raise ValueError(f'Row {line}: {name} invalid')
            for name in ('queues', 'hits', 'overlap', 'wg', 'subgroup', 'run', 'iter', 'bytes', 'ram_bytes', 'vram_bytes'):
                if not row[name].is_integer():
                    raise ValueError(f'Row {line}: {name} noninteger')
                row[name] = int(row[name])
            if row['mode'] not in ('resident', 'known', 'real'):
                raise ValueError(f'Row {line}: invalid mode')
            if row['bytes'] != (10 - row['hits']) * record_bytes:
                raise ValueError(f'Incorrect byte count in row {line}')
            if row['error'] > 1e-3:
                raise ValueError(f'Row {line} exceeds the reference tolerance')
            if row['wall_ms'] <= 0 or bool(row['bytes']) != bool(row['dma_ms']):
                raise ValueError(f'Row {line}: invalid duration')
            if bool(row['delay_ms']) != bool(row['target_ms']) or (row['mode'] != 'real' and row['wait_ms']):
                raise ValueError(f'Unexpected wait or delay in row {line}')
            groups[tuple(row[name] for name in KEY)].append(row)
    if not groups:
        raise ValueError('Empty CSV')
    expected = {(run, iteration) for run in (1, 2, 3) for iteration in range(1, 1001)}
    for key, rows in groups.items():
        if len(rows) != 3000 or {(r['run'], r['iter']) for r in rows} != expected:
            raise ValueError(f'Incomplete or duplicate runs: {key}')
        if len({r['bytes'] for r in rows}) != 1:
            raise ValueError(f'Inconsistent byte counts: {key}')
    resident = {key[5:] for key in groups if key[:5] == ('resident', 1, 10, 0, 0)}
    if resident != {(wg, subgroup) for wg in (64, 128, 256) for subgroup in (0, 1)}:
        raise ValueError('Missing resident configurations')
    for mode in ('known', 'real'):
        for queues in (1, 2):
            for hits in (0, 2, 5, 8, 10):
                if not any(k[:5] == (mode, queues, hits, 1, 0) for k in groups):
                    raise ValueError(f'Missing case {mode}, queues={queues}, hits={hits}')
    for overlap in (0, 1):
        for target in (0, .25, .5, 1):
            if not any(k[:5] == ('real', 2, 0, overlap, target) for k in groups):
                raise ValueError(f'Missing overlap case {overlap}, delay {target}')
    if len(groups) != 33 or any(k[0] != 'resident' and k[5:] != (128, 1) for k in groups):
        raise ValueError('Unexpected case matrix')
    print(f'## Results for layers.{layer}\n\nThree runs of 1,000 iterations per case. GB/s uses decimal units. GPU intervals may overlap and should not be added. Synthetic GPU work supplies the delay.\n')
    print('| Mode | Queues | Hits | Overlap | Delay ms | WG | Subgroup | Bytes | p50 ms | p95 ms | GB/s DMA | GB/s total | p50 per run ms | Peak process RAM (B) | Peak sampled VRAM (B) | Max error |')
    print('|' + '---|' * 16)
    for key, rows in sorted(groups.items()):
        med = lambda field: percentile([row[field] for row in rows], .5)
        series = ', '.join(f"{percentile([r['wall_ms'] for r in rows if r['run'] == run], .5):.3f}" for run in (1, 2, 3))
        size, dma, wall = rows[0]['bytes'], med('dma_ms'), med('wall_ms')
        values = [*key, size, f'{wall:.3f}', f"{percentile([r['wall_ms'] for r in rows], .95):.3f}", f'{size / dma / 1e6:.3f}' if dma else '—', f'{size / wall / 1e6:.3f}', series, max(r['ram_bytes'] for r in rows), max(r['vram_bytes'] for r in rows), f"{max(r['error'] for r in rows):.6g}"]
        print('| ' + ' | '.join(map(str, values)) + ' |')
    print('\n## Median by stage in ms\n')
    print('| Case (mode, queues, hits, overlap, delay, WG, subgroup) | ' + ' | '.join(TIMES) + ' |')
    print('|' + '---|' * (len(TIMES) + 1))
    for key, rows in sorted(groups.items()):
        print('| ' + ', '.join(map(str, key)) + ' | ' + ' | '.join(f"{percentile([r[t] for r in rows], .5):.3f}" for t in TIMES) + ' |')
    print('\n## Effect of scheduling work early with two queues and zero hits\n\n| Target ms | Observed serial delay in ms | Observed concurrent delay in ms | Serial p50 ms | Concurrent p50 ms | Difference ms |\n|---|---|---|---|---|---|')
    for key, rows in sorted(groups.items()):
        if key[:4] != ('real', 2, 0, 0):
            continue
        other = ('real', 2, 0, 1, *key[4:])
        if other in groups:
            serial = percentile([r['wall_ms'] for r in rows], .5)
            concurrent = percentile([r['wall_ms'] for r in groups[other]], .5)
            ds = percentile([r['delay_ms'] for r in rows], .5)
            dc = percentile([r['delay_ms'] for r in groups[other]], .5)
            print(f'| {key[4]} | {ds:.3f} | {dc:.3f} | {serial:.3f} | {concurrent:.3f} | {serial - concurrent:.3f} |')


if __name__ == '__main__':
    try:
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')
        parser = argparse.ArgumentParser()
        parser.add_argument("csv", nargs="?")
        parser.add_argument("--layer", type=int, choices=[5, 7], default=5)
        args = parser.parse_args()
        report(args.csv or f"results/l{args.layer}.csv", args.layer)
    except (ValueError, OSError, csv.Error) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
