"""Tiny CPU-only fixtures for conservative BF16 cache maintenance."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('cache', Path(__file__).resolve().parents[1] /
                                             'experiments/trellis_hip/qwen_bf16_cache.py')
cache = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cache)


def hashed(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def reference(out):
    folder = out / 'reference'
    folder.mkdir()
    previous = None
    for i in range(40):
        data = bytes([i])
        write(folder / f'stage-{i:02}.json', dict(layer=i, parent=previous,
              sha256=hashed(data), eval_sha256=cache.EVAL, index_sha256='a'*64,
              revision='revision', batch=16, hip_runtime=70253211,
              hip_sha256='b'*64, torch='torch', transformers='transformers'))
        previous = hashed(data)
    for name, i in [('state-0.raw', 38), ('state-1.raw', 37), ('hidden.bf16', 39)]:
        (folder / name).write_bytes(bytes([i]))


def quantization(out, verified):
    banks = out / 'banks'
    payload = struct.pack('<H16x', 1)
    manifest = dict(format='trellis-h64-circular-v1', table_sha256=cache.TABLE,
                    base_header_sha256=cache.HEADER, layers={str(i): hashed(payload) for i in range(40)})
    write(banks / 'manifest.json', manifest)
    mh = cache.digest(banks / 'manifest.json')
    write(verified / 'verification-owner.json', dict(schema='qwen-bank-verification-v1',
          history=str(banks), manifest_sha256=mh, hip_sha256='b'*64, encoder_sha256='c'*64))
    previous = None
    for i in range(40):
        stem = f'layer-{i:02}'
        cap = dict(layer=i, inputs_sha256=hashed(b'input'), ids_sha256=hashed(b'ids'),
                   residual_sha256=hashed(bytes([i])), parent_residual=previous,
                   batch=16, tokens=262144, fit_sha256=cache.FIT, revision='revision',
                   index_sha256='a'*64, teacher='teacher', torch='torch',
                   transformers='transformers', hip_runtime=70253211, hip_sha256='b'*64)
        previous = cap['residual_sha256']
        write(out / 'capture' / (stem + '.json'), cap)
        write(verified / 'capture' / (stem + '.json'), cap)
        enc = dict(layer=i, inputs_sha256=cap['inputs_sha256'], ids_sha256=cap['ids_sha256'],
                   bank_sha256=hashed(payload), bank_bytes=len(payload),
                   format='trellis-h64-circular-v1', table_sha256=cache.TABLE,
                   fit_sha256=cache.FIT, tokens=262144, revision='revision',
                   index_sha256='a'*64, source='BF16', captures='BF16', hip_runtime=70253211,
                   hip_sha256='b'*64, encoder_sha256='c'*64)
        write(banks / (stem + '.json'), enc)
        (banks / (stem + '.bin')).write_bytes(payload)
        (out / 'capture' / (stem + '.bf16')).write_bytes(b'input')
        (out / 'capture' / (stem + '.ids')).write_bytes(b'ids')
        write(verified / 'verified' / (stem + '.json'), dict(layer=i,
              manifest_sha256=mh, bank_sha256=hashed(payload), encoder=enc,
              capture_sha256=cache.digest(verified / 'capture' / (stem + '.json'))))
    for parity, i in [(0, 38), (1, 39)]:
        (out / 'capture' / f'state-{parity}.raw').write_bytes(bytes([i]))


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / 'out'
        self.out.mkdir()
        self.verified = Path(self.temp.name) / 'verified'

    def test_reference_dry_run_apply_and_idempotence(self):
        reference(self.out)
        before = set(self.out.rglob('*'))
        plan = cache.run(self.out)
        self.assertEqual(len(plan['files']), 2)
        self.assertEqual(before, set(self.out.rglob('*')))
        result = cache.run(self.out, apply=True)
        self.assertTrue(Path(result['receipt']).is_file())
        self.assertTrue((self.out / 'reference/hidden.bf16').is_file())
        self.assertEqual(len(list((self.out / 'reference').glob('stage-*.json'))), 40)
        self.assertEqual(cache.run(self.out, apply=True)['files'], [])

    def test_reference_rejects_changes_and_incomplete_chain(self):
        reference(self.out)
        for path in ('state-0.raw', 'hidden.bf16', 'stage-39.json'):
            target = self.out / 'reference' / path
            original = target.read_bytes()
            target.write_bytes(b'altered')
            with self.assertRaises((ValueError, KeyError)):
                cache.run(self.out, apply=True)
            self.assertTrue((self.out / 'reference/state-1.raw').exists())
            self.assertFalse(list(self.out.glob('cache-cleanup-*.json')))
            target.write_bytes(original)

    def test_capture_requires_independent_verification(self):
        quantization(self.out, self.verified)
        with patch.object(cache, 'BANK_BYTES', 18):
            self.assertEqual(cache.run(self.out)['files'], [])
            self.assertEqual(len(cache.run(self.out, self.verified)['files']), 82)
            result = cache.run(self.out, self.verified, apply=True)
            self.assertEqual(len(result['files']), 82)
            self.assertEqual(len(list((self.out / 'banks').glob('*.bin'))), 40)
            self.assertEqual(len(list((self.out / 'capture').glob('*.json'))), 40)
            self.assertEqual(cache.run(self.out, self.verified, apply=True)['files'], [])

    def test_rejects_bad_banks_verification_and_captures(self):
        quantization(self.out, self.verified)
        cases = [self.out / 'banks/layer-39.bin', self.out / 'capture/layer-39.ids',
                 self.verified / 'verified/layer-39.json', self.verified / 'capture/layer-39.json']
        with patch.object(cache, 'BANK_BYTES', 18):
            for path in cases:
                original = path.read_bytes()
                path.write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    cache.run(self.out, self.verified, apply=True)
                self.assertTrue((self.out / 'capture/layer-00.bf16').exists())
                self.assertFalse(list(self.out.glob('cache-cleanup-*.json')))
                path.write_bytes(original)

    def test_missing_caches_allowed_but_missing_bank_rejected(self):
        quantization(self.out, self.verified)
        (self.out / 'capture/layer-00.bf16').unlink()
        with patch.object(cache, 'BANK_BYTES', 18):
            self.assertEqual(len(cache.run(self.out, self.verified)['files']), 81)
            (self.out / 'banks/layer-39.bin').unlink()
            with self.assertRaises(ValueError):
                cache.run(self.out, self.verified)

    def test_absent_reference_states_skip_legacy_receipts(self):
        reference(self.out)
        for name in ('state-0.raw', 'state-1.raw'):
            (self.out / 'reference' / name).unlink()
        (self.out / 'reference/stage-39.json').write_text('{}')
        self.assertEqual(cache.run(self.out)['files'], [])

    def test_legacy_capture_provenance(self):
        quantization(self.out, self.verified)
        for path in (self.out / 'capture').glob('*.json'):
            record = json.loads(path.read_bytes())
            del record['hip_runtime'], record['hip_sha256']
            write(path, record)
        with patch.object(cache, 'BANK_BYTES', 18):
            self.assertEqual(len(cache.run(self.out, self.verified)['files']), 82)

    def test_receipt_must_be_saved_before_deletion(self):
        reference(self.out)
        with patch.object(cache.os, 'fsync', side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):
                cache.run(self.out, apply=True)
        self.assertTrue((self.out / 'reference/state-0.raw').exists())

    def test_link_rejected(self):
        reference(self.out)
        path = self.out / 'reference/state-0.raw'
        path.unlink()
        outside = Path(self.temp.name) / 'outside'
        outside.write_bytes(bytes([38]))
        try:
            path.symlink_to(outside)
        except OSError:
            self.skipTest('Symlink permission unavailable')
        with self.assertRaises(ValueError):
            cache.run(self.out, apply=True)
        self.assertTrue(outside.exists())

    def test_reparse_ancestor_rejected_without_symlink_privilege(self):
        reference(self.out)
        original = Path.lstat
        linked = self.out / 'reference'

        def attributes(path, *args, **kwargs):
            info = original(path, *args, **kwargs)
            if path == linked:
                return SimpleNamespace(st_mode=info.st_mode, st_nlink=info.st_nlink,
                                       st_file_attributes=0x400)
            return info

        with patch.object(Path, 'lstat', attributes):
            with self.assertRaises(ValueError):
                cache.run(self.out, apply=True)

    def test_semantic_chain_and_independent_digest_mismatch(self):
        reference(self.out)
        path = self.out / 'reference/stage-38.json'
        record = cache.load(path)
        record['parent'] = 'f' * 64
        write(path, record)
        with self.assertRaises(ValueError):
            cache.run(self.out, apply=True)
        # Remove no real data; a separate empty output isolates the capture fixture.
        target = Path(self.temp.name) / 'quant'
        target.mkdir()
        quantization(target, self.verified)
        path = self.verified / 'verified/layer-39.json'
        record = cache.load(path)
        record['encoder']['ids_sha256'] = 'f' * 64
        write(path, record)
        with patch.object(cache, 'BANK_BYTES', 18):
            with self.assertRaises(ValueError):
                cache.run(target, self.verified, apply=True)
        self.assertTrue((target / 'capture/layer-00.ids').exists())

    def test_bank_scales_checked_independently_of_sha(self):
        path = self.out / 'bad.bin'
        payload = struct.pack('<H16x', 0)
        path.write_bytes(payload)
        with patch.object(cache, 'BANK_BYTES', 18):
            with self.assertRaises(ValueError):
                cache.bank(path, hashed(payload))

    def test_lock_is_required(self):
        reference(self.out)
        with cache.exclusive(self.out):
            with self.assertRaises(OSError):
                cache.run(self.out, apply=True)
        self.assertTrue((self.out / 'reference/state-0.raw').exists())


if __name__ == '__main__':
    unittest.main()
