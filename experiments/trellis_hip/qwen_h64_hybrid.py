"""Paired CPU decoder check under partial H64 residency on one Windows Radeon."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
from threading import Timer

from qwen_h64_smoke import FIXTURE_SHA256, cases
from serve_qwen_h64 import (DIGESTS, FREQUENCY, MODEL, SDK_DLLS, evaluation_environment,
                            serve_command, verify_digest, verify_size)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_request(lines, n):
    tokens, scores = [], []
    for line in lines:
        words = line.split()
        if words[0] == 'T':
            tokens.append(int(words[1]))
        elif words[0] == 'P':
            if len(words) != 8 or not all(math.isfinite(float(x.split(':')[-1])) for x in words[2:]):
                raise ValueError('Expected five finite scores')
            scores.append(line)
    d = lines[-1].split()
    if (len(tokens) != n or not any(tokens) or not all(0 <= i < 248320 for i in tokens)
            or [int(p.split()[1]) for p in scores] != tokens):
        raise ValueError('Invalid IDs or scores')
    if (len(d) != 17 or d[:3] != ['DONE', str(n), '128'] or d[5:9] != ['length', '0', '0', '0']
            or d[12:13] != ['0'] or float(d[13]) != 0
            or d[14:] != ['128', '0', str(n)]
            or not all(math.isfinite(float(v)) and float(v) > 0 for v in d[3:5])):
        raise ValueError(f'Unexpected DONE or file traffic: {d}')
    hits, lookups = map(int, d[9:11])
    if not 0 <= hits < lookups == 40 * 8 * n:
        raise ValueError('Expected partial expert residency on every request')
    return dict(ids=tokens, printed_scores=hashlib.sha256('\n'.join(scores).encode()).hexdigest(),
                hits=hits, lookups=lookups, prefill_ms=float(d[3]), decode_ms=float(d[4]))


def session(proc, raw, slots):
    def until(tag):
        lines = []
        while True:
            data = proc.stdout.readline()
            raw.write(data)
            line = data.decode('utf-8', errors='replace').strip()
            if not line or line.startswith('ERR'):
                raise ValueError(f'Caldera stopped before {tag}: {line}')
            lines.append(line)
            if line.split()[0] == tag:
                return lines

    intro = until('READY')
    required = {f'expert_slots={slots}', 'spill_experts=0', 'quant=Trellis-H64-2.25', 'spec=1'}
    if intro[-1] != 'READY 1024 stop' or not required.issubset(' '.join(intro).split()):
        raise ValueError('Wrong cache, format or server configuration')
    workers = [f for f in ' '.join(intro).split() if f.startswith('pool_workers=')]
    if len(workers) != 1 or int(workers[0].split('=')[1]) < 1:
        raise ValueError('Missing CPU worker count')
    data = dict(workers=int(workers[0].split('=')[1]))
    for case, n in zip(cases()[:2], [16, 64], strict=True):
        cmd = f'GEN {n} temperature=0 logprobs=5 ' + ','.join(map(str, case['prompt']))
        proc.stdin.write((cmd+'\n').encode())
        proc.stdin.flush()
        data[case['name']] = checked_request(until('DONE'), n)
    proc.stdin.write(b'QUIT\n')
    proc.stdin.flush()
    if proc.wait() != 0:
        raise ValueError('Caldera failed on exit')
    return data


def placement_flags(slots):
    if not 0 < slots < 10240:
        raise ValueError("Choose a partial expert cache")
    return ['--expert-cache', str(slots), '--resident-experts', '--stats',
            '--reproducible', '--adapt-swaps', '0', '--peer-adapt-swaps', '0']


def leg(args, engine, expected, stem, decoder):
    verify_digest(engine, expected)
    env = evaluation_environment(engine)
    cmd = serve_command(engine, args.model, args.profile, 0)
    cmd += placement_flags(args.slots)
    record = dict(passed=False, argv=cmd, engine_sha256=expected, visible=env['HIP_VISIBLE_DEVICES'])
    try:
        with stem.with_suffix('.out').open('xb', buffering=0) as raw, stem.with_suffix('.err').open('xb') as err:
            with subprocess.Popen(cmd, cwd=engine.parent, env=env, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=err) as proc:
                watchdog = Timer(300, proc.kill)
                watchdog.start()
                try:
                    record['requests'] = session(proc, raw, args.slots)
                finally:
                    watchdog.cancel()
                    if proc.poll() is None:
                        proc.kill()
                    record['exit'] = proc.wait()
        log = stem.with_suffix('.err').read_text(errors='replace')
        if f'H64 row decoder: {decoder}' not in log:
            raise ValueError(f'No observed {decoder} CPU dispatch')
        record['decoder'] = decoder
        if not all(s in log for s in ('9070 XT', '/ runtime 70253.21', '10240 ranked pairs',
                                       f'pre-filled {args.slots} of {args.slots}', 'resident RAM mode',
                                       'adaptive swaps off', '(page-locked)',
                                       f'token graph hit path: {args.slots} resident experts')):
            raise ValueError('Missing device, runtime or placement evidence')
        record['passed'] = True
        return record['requests']
    finally:
        stem.with_suffix('.json').write_text(json.dumps(record, indent=2), encoding='utf-8')


def summarize(rows):
    if len(rows) != 4:
        raise ValueError('Incomplete ABBA')
    for row in rows:
        if row['workers'] != rows[0]['workers']:
            raise ValueError('CPU worker count changed')
        for name in ('warm', 'English0'):
            for key in ('ids', 'printed_scores', 'hits', 'lookups'):
                if row[name][key] != rows[0][name][key]:
                    raise ValueError(f'Different {key} for {name}. No speed comparison.')
    result = {}
    for key, i, j in [('A', 0, 3), ('B', 1, 2)]:
        measured = [rows[k]['English0'] for k in (i, j)]
        result[key] = dict(decode_ms=[r['decode_ms'] for r in measured],
                           prefill_ms=[r['prefill_ms'] for r in measured],
                           misses=[r['lookups'] - r['hits'] for r in measured])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'candidate', 'profile', 'model', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--slots', type=int, default=4096)
    args = parser.parse_args()
    if not 0 < args.slots < 10240:
        parser.error('Choose a partial expert cache')
    args.model, args.profile = args.model.resolve(), args.profile.resolve()
    verify_size(args.model)
    verify_digest(args.model, DIGESTS[MODEL])
    verify_digest(args.profile, DIGESTS[FREQUENCY])
    engines = dict(A=args.baseline.resolve(), B=args.candidate.resolve())
    hashes = {k: digest(v) for k, v in engines.items()}
    if hashes['A'] == hashes['B']:
        raise ValueError('Expected different binaries')
    configs = {k: json.loads((v.parent/'h64-config.json').read_bytes()) for k, v in engines.items()}
    for key, config in configs.items():
        if config['engine_sha256'] != hashes[key] or config['cpu_avx2'] is not (key == 'B'):
            raise ValueError(f'Wrong AVX2 build receipt for {key}')
    for entry in ('recipe_sha256', 'cmake_sha256'):
        if configs['A'][entry] != configs['B'][entry]:
            raise ValueError(f'Build mismatch: {entry}')
    args.out.mkdir(parents=True, exist_ok=False)
    plan = dict(order='ABBA', configs=configs, slots=args.slots, engines=hashes, sdk=SDK_DLLS, profile=DIGESTS[FREQUENCY],
                model=DIGESTS[MODEL], fixture=FIXTURE_SHA256, prompts=['warm', 'English0'],
                lengths=[16, 64], requested_spec=0, expected_window=1)
    (args.out/'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    rows = []
    for i, key in enumerate(plan['order']):
        rows.append(leg(args, engines[key], hashes[key], args.out/f'{i}{key}',
                        'AVX2' if key == 'B' else 'portable'))
        print(i, key, rows[-1]['English0']['decode_ms'], flush=True)
    result = summarize(rows)
    (args.out/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
