"""Re-encode one layer at a time and compare against read-only historical banks."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from qwen_bf16_run import (BASE_HEADER, FIT_SHA256, TABLE_SHA256, call, check_chain,
                           check_sdk, log, prepare_inputs, verify_inventory)
from qwen_bf16_encode import atomic_write
from qwen_bf16_shards import _unique


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def reference(folder):
    path = folder / 'manifest.json'
    manifest = load(path)
    if (manifest.get('format') != 'trellis-h64-circular-v1'
        or manifest.get('table_sha256') != TABLE_SHA256
        or manifest.get('base_header_sha256') != BASE_HEADER
        or set(manifest.get('layers', {})) != {str(i) for i in range(40)}
        or any(not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v)
               for v in manifest['layers'].values())):
        raise ValueError('Invalid historical manifest')
    return manifest, digest(path)


def compare(folder, manifest, layer, actual):
    expected = manifest['layers'][str(layer)]
    if digest(folder / f'layer-{layer:02}.bin') != expected or actual != expected:
        raise ValueError(f'Historical bank mismatch at layer {layer}')


def clean_layer(out, i, receipt):
    capture = load(out / 'capture' / f'layer-{i:02}.json')
    expected = ((out / 'banks' / f'layer-{i:02}.bin', receipt['bank_sha256']),
                (out / 'capture' / f'layer-{i:02}.bf16', capture['inputs_sha256']),
                (out / 'capture' / f'layer-{i:02}.ids', capture['ids_sha256']))
    for path, want in expected:
        if path.exists() and digest(path) != want:
            raise ValueError(f'Refusing to remove changed temporary file: {path}')
    bank_receipt = out / 'banks' / f'layer-{i:02}.json'
    if bank_receipt.exists() and load(bank_receipt) != receipt['encoder']:
        raise ValueError(f'Refusing to remove changed temporary file: {bank_receipt}')
    for path, _ in expected:
        path.unlink(missing_ok=True)
    bank_receipt.unlink(missing_ok=True)


def check_space(out, layer):
    # A new state is written before replacing the older one. The two
    # surviving states already count against the current free space.
    needed = 6 * 2**30
    if shutil.disk_usage(out).free < needed:
        raise RuntimeError(f'Layer {layer} needs 6 GiB free for capture, state and bank')


def check_receipt(rec, identity, i, cap):
    encoder = rec.get('encoder', {})
    for key, value in dict(layer=i, hip_sha256=identity['hip_sha256'], hip_runtime=70253211,
                           encoder_sha256=identity['encoder_sha256'], table_sha256=TABLE_SHA256,
                           bank_sha256=rec['bank_sha256'], inputs_sha256=cap['inputs_sha256'],
                           ids_sha256=cap['ids_sha256'], fit_sha256=FIT_SHA256).items():
        if encoder.get(key) != value:
            raise ValueError(f'Verification receipt mismatch at layer {i}: {key}')


def run(args):
    import msvcrt
    out = args.out.resolve()
    root = args.root.resolve()
    history = args.existing_banks.resolve()
    for path in (root, history, args.corpus_export.resolve(), args.hip.resolve(), args.encoder.resolve(), args.teacher_runtime.resolve()):
        if out == path or out in path.parents or path in out.parents:
            raise ValueError(f'Output overlaps an input: {path}')
    if not out.exists():
        out.mkdir(parents=True)
    marker = out / 'verification-owner.json'
    manifest, manifest_hash = reference(history)
    identity = dict(schema='qwen-bank-verification-v1', root=str(root), history=str(history),
                    manifest_sha256=manifest_hash, corpus=str(args.corpus_export.resolve()),
                    batch=args.batch, teacher_runtime=str(args.teacher_runtime.resolve()),
                    encoder_device=args.encoder_device, encoder_sha256=digest(args.encoder.resolve() / 'trellis_tiled.dll'),
                    hip_sha256=digest(check_sdk(args.hip.resolve() / 'bin')),
                    scripts={name: digest(Path(__file__).parent / name) for name in (
                        'qwen_bf16_verify_banks.py', 'qwen_bf16_run.py', 'qwen_bf16_forward.py',
                        'qwen_bf16_encode.py', 'qwen_bf16_shards.py', 'qwen_bf16_ple.py',
                        'qwen_h64.py', 'qwen_hip_sdk.py')})
    if marker.exists():
        if any((out / d).is_symlink() or (out / d).is_junction()
               for d in ('capture', 'banks', 'verified')):
            raise ValueError('Unexpected linked verification directory')
        if load(marker) != identity:
            raise ValueError('Verification identity changed')
    else:
        if any(out.iterdir()):
            raise ValueError('Output must be an empty dedicated directory')
        atomic_write(marker, json.dumps(identity, indent=2).encode())
    with (out / 'gpu.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        teacher, enc, corpus, encoder = prepare_inputs(args, out)
        inventory = out / 'inventory.json'
        inv = verify_inventory(root, inventory, partial=True)
        if not inv['complete']:
            raise ValueError('Incomplete BF16 inventory')
        hip_hash = digest(check_sdk(args.hip.resolve() / 'bin'))
        captured = check_chain(out / 'capture', inv, args.batch, FIT_SHA256, teacher_hip=hip_hash)
        receipts = out / 'verified'
        receipts.mkdir(exist_ok=True)
        completed = 0
        for i in range(40):
            path = receipts / f'layer-{i:02}.json'
            if not path.exists():
                continue
            rec = load(path)
            if i != completed or rec.get('layer') != i or rec.get('manifest_sha256') != manifest_hash:
                raise ValueError('Invalid verification receipt chain')
            compare(history, manifest, i, rec.get('bank_sha256'))
            cap = load(out / 'capture' / f'layer-{i:02}.json')
            if rec.get('capture_sha256') != digest(out / 'capture' / f'layer-{i:02}.json'):
                raise ValueError('Capture receipt changed')
            check_receipt(rec, identity, i, cap)
            completed += 1
        if captured not in (completed, completed + 1):
            raise ValueError('Unexpected incomplete capture chain')
        if captured:
            cap = load(out / 'capture' / f'layer-{captured-1:02}.json')
            if digest(out / 'capture' / f'state-{(captured-1)%2}.raw') != cap['residual_sha256']:
                raise ValueError('Rolling state mismatch')
        # A crash after receipt publication can leave temporary files behind.
        # Only clean files belonging to layers whose receipts were revalidated above.
        for i in range(completed):
            clean_layer(out, i, load(receipts / f'layer-{i:02}.json'))
        forward = ('--root', root, '--out', out, '--corpus', corpus)
        if args.stop < completed:
            raise ValueError('Requested stop precedes verified layers')
        for i in range(completed, args.stop):
            check_space(out, i)
            if i >= captured:
                call('qwen_bf16_forward.py', teacher, *forward, '--stop', i+1, '--batch', args.batch)
            banks = out / 'banks'
            call('qwen_bf16_encode.py', enc, '--root', root, '--inventory', inventory,
                 '--capture', out / 'capture', '--layer', i, '--out', banks, '--encoder', encoder)
            bank = banks / f'layer-{i:02}.bin'
            rec = load(banks / f'layer-{i:02}.json')
            actual = digest(bank)
            if rec.get('bank_sha256') != actual:
                raise ValueError('Generated bank receipt mismatch')
            compare(history, manifest, i, actual)
            receipt = dict(layer=i, bank_sha256=actual, manifest_sha256=manifest_hash,
                           capture_sha256=digest(out / 'capture' / f'layer-{i:02}.json'), encoder=rec)
            check_receipt(receipt, identity, i, load(out / 'capture' / f'layer-{i:02}.json'))
            atomic_write(receipts / f'layer-{i:02}.json', json.dumps(receipt, indent=2).encode())
            clean_layer(out, i, receipt)
            log('Verified historical bank', i, actual)
        log('Verified bank prefix', args.stop, 'of 40')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'out', 'existing-banks', 'hip', 'encoder', 'teacher-runtime', 'corpus-export'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--encoder-device', required=True)
    p.add_argument('--batch', type=int, default=16, choices=range(1, 65))
    p.add_argument('--stop', type=int, default=40, choices=range(1, 41),
                   help='Exclusive layer limit for a bounded verification or restart')
    args = p.parse_args()
    args.check_inputs = False
    args.wait = False
    run(args)
