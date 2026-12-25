"""CPU-only checks of historical comparison and manifest validation."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'trellis_hip'))
import qwen_bf16_verify_banks as verify

REAL_CHECK_SPACE = verify.check_space


class HistoricalBanks(unittest.TestCase):
    def test_compare_detects_changed_reference_and_generated_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = b'historical bank'
            (folder / 'layer-00.bin').write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            manifest = {'layers': {'0': digest}}
            verify.compare(folder, manifest, 0, digest)
            with self.assertRaises(ValueError):
                verify.compare(folder, manifest, 0, '0' * 64)
            (folder / 'layer-00.bin').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify.compare(folder, manifest, 0, digest)

    def test_cleanup_refuses_modified_files_and_accepts_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'capture').mkdir()
            (out / 'banks').mkdir()
            raw = b'capture'
            h = hashlib.sha256(raw).hexdigest()
            capture = {'inputs_sha256': h, 'ids_sha256': h}
            (out / 'capture' / 'layer-00.json').write_text(json.dumps(capture))
            target = out / 'capture' / 'layer-00.bf16'
            target.write_bytes(b'changed')
            receipt = {'bank_sha256': h, 'encoder': {}}
            with self.assertRaises(ValueError):
                verify.clean_layer(out, 0, receipt)
            self.assertTrue(target.exists())
            target.write_bytes(raw)
            verify.clean_layer(out, 0, receipt)
            self.assertFalse(target.exists())
            verify.clean_layer(out, 0, receipt)

    def test_manifest_requires_all_layers_and_matching_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = dict(format='trellis-h64-circular-v1', table_sha256=verify.TABLE_SHA256,
                            base_header_sha256=verify.BASE_HEADER,
                            layers={str(i): 'a' * 64 for i in range(40)})
            path = folder / 'manifest.json'
            path.write_text(json.dumps(manifest))
            observed, digest = verify.reference(folder)
            self.assertEqual(observed, manifest)
            self.assertEqual(digest, verify.digest(path))
            del manifest['layers']['39']
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                verify.reference(folder)


class SimulatedRun(unittest.TestCase):
    """Exercise the real supervisor using tiny files and simulated GPU children."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        for name in ('root', 'history', 'corpus', 'hip', 'encoder', 'runtime'):
            (base / name).mkdir()
        (base / 'encoder' / 'trellis_tiled.dll').write_bytes(b'encoder')
        self.hip_file = base / 'hip' / 'runtime.dll'
        self.hip_file.write_bytes(b'hip')
        self.args = SimpleNamespace(root=base/'root', out=base/'output', existing_banks=base/'history',
                                    corpus_export=base/'corpus', hip=base/'hip', encoder=base/'encoder',
                                    teacher_runtime=base/'runtime', encoder_device='0', batch=16, stop=1)
        layers = {}
        for i in range(40):
            raw = f'bank-{i}'.encode()
            (base/'history'/f'layer-{i:02}.bin').write_bytes(raw)
            layers[str(i)] = hashlib.sha256(raw).hexdigest()
        (base/'history'/'manifest.json').write_text(json.dumps(dict(
            format='trellis-h64-circular-v1', table_sha256=verify.TABLE_SHA256,
            base_header_sha256=verify.BASE_HEADER, layers=layers)))
        self.calls = []
        for name, value in (
            ('check_sdk', lambda _: self.hip_file),
            ('prepare_inputs', lambda args, out: ({}, {}, args.corpus_export, args.encoder)),
            ('verify_inventory', lambda *a, **k: {'complete': True}),
            ('check_chain', self.fake_chain), ('call', self.fake_call),
            ('check_space', lambda *a: None), ('log', lambda *a: None)):
            mock = patch.object(verify, name, side_effect=value)
            mock.start()
            self.addCleanup(mock.stop)

    def fake_chain(self, directory, *args, **kwargs):
        return len(list(directory.glob('layer-*.json'))) if directory.exists() else 0

    def fake_call(self, name, env, *args):
        self.calls.append(name)
        out = self.args.out
        if name == 'qwen_bf16_forward.py':
            i = int(args[args.index('--stop') + 1]) - 1
            folder = out/'capture'
            folder.mkdir(exist_ok=True)
            inputs, ids, state = f'input-{i}'.encode(), f'ids-{i}'.encode(), f'state-{i}'.encode()
            h = lambda data: hashlib.sha256(data).hexdigest()
            (folder/f'layer-{i:02}.bf16').write_bytes(inputs)
            (folder/f'layer-{i:02}.ids').write_bytes(ids)
            (folder/f'state-{i%2}.raw').write_bytes(state)
            (folder/f'layer-{i:02}.json').write_text(json.dumps(dict(
                inputs_sha256=h(inputs), ids_sha256=h(ids), residual_sha256=h(state))))
        else:
            i = int(args[args.index('--layer') + 1])
            folder = out/'banks'
            folder.mkdir(exist_ok=True)
            raw = (self.args.existing_banks/f'layer-{i:02}.bin').read_bytes()
            (folder/f'layer-{i:02}.bin').write_bytes(raw)
            cap = verify.load(out/'capture'/f'layer-{i:02}.json')
            identity = verify.load(out/'verification-owner.json')
            record = dict(layer=i, hip_sha256=identity['hip_sha256'], hip_runtime=70253211,
                          encoder_sha256=identity['encoder_sha256'], table_sha256=verify.TABLE_SHA256,
                          bank_sha256=hashlib.sha256(raw).hexdigest(), inputs_sha256=cap['inputs_sha256'],
                          ids_sha256=cap['ids_sha256'], fit_sha256=verify.FIT_SHA256)
            (folder/f'layer-{i:02}.json').write_text(json.dumps(record))

    def test_stop_and_resume_without_recapturing_verified_layer(self):
        verify.run(self.args)
        self.assertEqual(len(self.calls), 2)
        self.assertTrue((self.args.out/'verified'/'layer-00.json').exists())
        self.assertFalse((self.args.out/'banks'/'layer-00.bin').exists())
        self.args.stop = 2
        verify.run(self.args)
        self.assertEqual(self.calls.count('qwen_bf16_forward.py'), 2)
        self.assertEqual(self.calls.count('qwen_bf16_encode.py'), 2)
        self.assertTrue((self.args.out/'verified'/'layer-01.json').exists())
        self.assertFalse(list((self.args.out/'banks').glob('*.bin')))
        self.assertEqual(len(list((self.args.out/'capture').glob('*.json'))), 2)
        self.args.stop = 40
        verify.run(self.args)
        self.assertEqual(self.calls.count('qwen_bf16_forward.py'), 40)
        self.assertEqual(self.calls.count('qwen_bf16_encode.py'), 40)
        self.assertEqual(len(list((self.args.out/'verified').glob('*.json'))), 40)
        self.assertFalse(list((self.args.out/'banks').glob('*.bin')))
        self.assertFalse(list((self.args.out/'capture').glob('*.bf16')))

    def test_insufficient_space_stops_before_children(self):
        with patch.object(verify, 'check_space', side_effect=REAL_CHECK_SPACE), \
             patch.object(verify.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(RuntimeError, '6 GiB'):
                verify.run(self.args)
        self.assertFalse(self.calls)

    def test_changed_provenance_rejected_before_child(self):
        verify.run(self.args)
        self.calls.clear()
        self.args.batch = 8
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            verify.run(self.args)
        self.assertFalse(self.calls)

    def test_equal_but_wrong_receipt_types_never_resume(self):
        verify.run(self.args)
        self.calls.clear()
        path = self.args.out/'verified'/'layer-00.json'
        original = path.read_bytes()
        for target, key, wrong in (('root', 'layer', False), ('encoder', 'hip_runtime', 70253211.0),
                                   ('root', 'encoder', None)):
            record = json.loads(original)
            (record if target == 'root' else record[target])[key] = wrong
            path.write_text(json.dumps(record))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'receipt'):
                verify.run(self.args)
            self.assertFalse(self.calls)

    def test_bad_receipt_rejected_before_child(self):
        verify.run(self.args)
        self.calls.clear()
        path = self.args.out/'verified'/'layer-00.json'
        receipt = verify.load(path)
        receipt['encoder']['hip_runtime'] = 1
        path.write_text(json.dumps(receipt))
        self.args.stop = 2
        with self.assertRaisesRegex(ValueError, 'receipt mismatch'):
            verify.run(self.args)
        self.assertFalse(self.calls)


class SpaceChecks(unittest.TestCase):
    def test_space_boundary(self):
        with patch.object(verify.shutil, 'disk_usage', return_value=SimpleNamespace(free=6*2**30-1)):
            with self.assertRaisesRegex(RuntimeError, '6 GiB'):
                verify.check_space(Path('.'), 0)
        with patch.object(verify.shutil, 'disk_usage', return_value=SimpleNamespace(free=6*2**30)):
            verify.check_space(Path('.'), 0)


if __name__ == '__main__':
    unittest.main()
