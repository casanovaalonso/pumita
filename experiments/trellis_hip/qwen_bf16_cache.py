"""Inspect disposable BF16 caches; deletion requires --apply (CPU, standard library only)."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import uuid

LAYERS = 40
BANK_BYTES = 256 * 3 * (2048 * 512 // 64 * 18)
TABLE = 'ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f'
HEADER = 'e4a5e833d00a5ab76a8179b61ea30707bae0999deb68bd9b3a9ca4d1a17d2700'
EVAL = '46573d363a73bae44f314eb6ebb3ff2092e2fce0b2e8be244b0197c643b71e84'
FIT = '72baeb4249e7df55d75b34ff83b7a588194a5cecc0431ae67e2e2217a621f90b'


def safe(path, missing=False):
    path = Path(os.path.abspath(path))
    for item in (*reversed(path.parents), path):
        try:
            info = item.lstat()
        except FileNotFoundError:
            if missing and item == path:
                return path
            raise ValueError(f'Missing path: {item}') from None
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError(f'Linked path: {item}')
    if not stat.S_ISDIR(info.st_mode) and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
        raise ValueError(f'Not a private regular file: {path}')
    return path


def digest(path):
    with safe(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError('Duplicate JSON keys')
    return result


def load(path):
    path = safe(path)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError(f'Oversized receipt: {path}')
    result = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError(f'Expected object: {path}')
    return result


def sha(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('Invalid SHA256')
    return value


def require(record, fields):
    if any(type(record.get(k)) is not type(v) or record[k] != v for k, v in fields.items()):
        raise ValueError(f'Receipt mismatch: {fields}')


def candidate(plan, path, expected):
    sha(expected)
    path = safe(path, missing=True)
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f'Changed cache: {path}')
        plan.append(dict(path=str(path), sha256=expected, bytes=path.stat().st_size))


def reference(out, plan):
    folder = out / 'reference'
    if not folder.exists():
        safe(folder, missing=True)
        return
    if not any(safe(folder / f'state-{i}.raw', missing=True).exists() for i in (0, 1)):
        return
    records = [load(folder / f'stage-{i:02}.json') for i in range(LAYERS)]
    fields = ('eval_sha256', 'index_sha256', 'revision', 'batch', 'hip_runtime',
              'hip_sha256', 'torch', 'transformers')
    common = {k: records[0][k] for k in fields}
    require(common, {'eval_sha256': EVAL})
    for k in ('index_sha256', 'hip_sha256'):
        sha(common[k])
    previous = None
    for i, record in enumerate(records):
        require(record, dict(common, layer=i, parent=previous))
        if 'probe_start' in record or 'probe_count' in record:
            raise ValueError('Probe reference is not a full reference')
        previous = sha(record['sha256'])
    if digest(folder / 'hidden.bf16') != previous:
        raise ValueError('Final reference hidden states changed')
    for parity, layer in ((0, 38), (1, 37)):
        candidate(plan, folder / f'state-{parity}.raw', records[layer]['sha256'])


def bank(path, expected):
    if safe(path).stat().st_size != BANK_BYTES or digest(path) != sha(expected):
        raise ValueError(f'Incomplete or changed bank: {path}')
    with path.open('rb') as stream:
        while data := stream.read(18 * 65536):
            if len(data) % 18 or any(not 0 < scale <= 0x68d5
                                    for (scale,) in struct.iter_unpack('<H16x', data)):
                raise ValueError(f'Invalid bank scales: {path}')


def captures(out, verified, plan):
    if verified is None:
        return
    verified = safe(verified)
    if out == verified or out in verified.parents or verified in out.parents:
        raise ValueError('Use an independent verification directory')
    banks = safe(out / 'banks')
    manifest_path = banks / 'manifest.json'
    manifest = load(manifest_path)
    require(manifest, dict(format='trellis-h64-circular-v1', table_sha256=TABLE,
                           base_header_sha256=HEADER))
    if set(manifest.get('layers', {})) != {str(i) for i in range(LAYERS)}:
        raise ValueError('Incomplete bank manifest')
    owner = load(verified / 'verification-owner.json')
    require(owner, dict(schema='qwen-bank-verification-v1', manifest_sha256=digest(manifest_path)))
    if safe(owner['history']) != banks:
        raise ValueError('Verification belongs to other banks')
    previous = None
    common = None
    for i in range(LAYERS):
        stem = f'layer-{i:02}'
        cap = load(out / 'capture' / (stem + '.json'))
        if common is None:
            common = {k: cap[k] for k in ('batch', 'tokens', 'fit_sha256', 'revision',
                       'index_sha256', 'teacher', 'torch', 'transformers')}
            common.update({k: cap[k] for k in ('hip_runtime', 'hip_sha256') if k in cap})
            require(common, dict(tokens=262144, fit_sha256=FIT))
        require(cap, dict(common, layer=i, parent_residual=previous))
        previous = sha(cap['residual_sha256'])
        enc = load(banks / (stem + '.json'))
        expected = dict(layer=i, inputs_sha256=sha(cap['inputs_sha256']),
                        ids_sha256=sha(cap['ids_sha256']), bank_sha256=sha(manifest['layers'][str(i)]),
                        bank_bytes=BANK_BYTES, format='trellis-h64-circular-v1',
                        table_sha256=TABLE, fit_sha256=FIT, tokens=common['tokens'],
                        revision=common['revision'], index_sha256=common['index_sha256'],
                        source='BF16', captures='BF16')
        require(enc, expected)
        bank(banks / (stem + '.bin'), expected['bank_sha256'])
        reproduced = load(verified / 'capture' / (stem + '.json'))
        rec = load(verified / 'verified' / (stem + '.json'))
        require(rec, dict(layer=i, manifest_sha256=owner['manifest_sha256'],
                          bank_sha256=expected['bank_sha256'],
                          capture_sha256=digest(verified / 'capture' / (stem + '.json'))))
        require(reproduced, dict(layer=i, inputs_sha256=expected['inputs_sha256'],
                                 ids_sha256=expected['ids_sha256'], residual_sha256=previous,
                                 parent_residual=cap['parent_residual'], hip_runtime=70253211,
                                 hip_sha256=owner['hip_sha256'], fit_sha256=FIT,
                                 revision=common['revision'], index_sha256=common['index_sha256']))
        reproduced_encoder = rec.get('encoder')
        if not isinstance(reproduced_encoder, dict):
            raise ValueError('Missing independent encoder receipt')
        require(reproduced_encoder, dict(expected, hip_runtime=70253211,
                hip_sha256=owner['hip_sha256'], encoder_sha256=owner['encoder_sha256']))
        candidate(plan, out / 'capture' / (stem + '.bf16'), expected['inputs_sha256'])
        candidate(plan, out / 'capture' / (stem + '.ids'), expected['ids_sha256'])
    for parity, layer in ((0, 38), (1, 39)):
        cap = load(out / 'capture' / f'layer-{layer:02}.json')
        candidate(plan, out / 'capture' / f'state-{parity}.raw', cap['residual_sha256'])


def inspect(out, verified=None):
    out = safe(out)
    plan = []
    reference(out, plan)
    captures(out, verified, plan)
    return plan


@contextmanager
def exclusive(out):
    path = safe(out / 'gpu.lock', missing=True)
    with path.open('a+b') as lock:
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == 'nt':
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def run(out, verified=None, apply=False):
    out = safe(out)
    if not apply:
        return dict(apply=False, files=inspect(out, verified), receipt=None)
    with exclusive(out):
        plan = inspect(out, verified)
        if not plan:
            return dict(apply=True, files=[], receipt=None)
        receipt = out / ('cache-cleanup-' + uuid.uuid4().hex + '.json')
        payload = dict(schema='qwen-bf16-cache-cleanup-v1', out=str(out),
                       verified=str(verified) if verified else None, files=plan)
        with receipt.open('x', encoding='utf-8') as stream:
            json.dump(payload, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        # Revalidate the whole deletion set after publication, before the first unlink.
        for entry in plan:
            if digest(Path(entry['path'])) != entry['sha256']:
                raise ValueError('Cache changed after inspection')
        for entry in plan:
            safe(Path(entry['path'])).unlink()
        return dict(apply=True, files=plan, receipt=str(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--verified', type=Path, help='Independent qwen_bf16_verify_banks.py output; enables capture cleanup')
    parser.add_argument('--apply', action='store_true', help='Save a receipt and remove only validated disposable caches')
    args = parser.parse_args()
    print(json.dumps(run(args.out, args.verified, args.apply), indent=2))
