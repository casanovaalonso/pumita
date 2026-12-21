import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from tools import infer


class OverlayCheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.model = root / 'model'
        self.model.mkdir()
        self.shard = 'consolidated-00001-of-00001.safetensors'
        header = b'{"weight":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}'
        self.shard_data = len(header).to_bytes(8, 'little') + header + b'\x00\x01'
        model_files = {
            'tekken.json': b'{}',
            'params.json': b'{}',
            'consolidated.safetensors.index.json': json.dumps(
                {'weight_map': {'weight': self.shard}}
            ).encode(),
            self.shard: self.shard_data,
        }
        for name, data in model_files.items():
            (self.model / name).write_bytes(data)
        digests = {name: hashlib.sha256(data).hexdigest() for name, data in model_files.items()}

        scale = root / 'results/scale'
        scale.mkdir(parents=True)
        (scale / 'capture.json').write_text(json.dumps({'provenance': {'files': digests}}))
        domain = root / 'results/domain'
        domain.mkdir()
        (domain / 'model_sha256.json').write_text(json.dumps({self.shard: digests[self.shard]}))
        self.enterContext(patch.object(infer, 'ROOT', root))

    def test_accepts_matching_checkpoint_at_custom_path(self):
        infer.verify_overlay_checkpoint(self.model)

    def test_rejects_modified_shard_with_same_header_and_size(self):
        (self.model / self.shard).write_bytes(self.shard_data[:-1] + b'\x02')
        with self.assertRaisesRegex(ValueError, 'Checkpoint SHA-256 mismatch.*consolidated-00001'):
            infer.verify_overlay_checkpoint(self.model)

    def test_rejects_modified_metadata_before_reading_shard(self):
        for name in infer.MODEL_METADATA:
            with self.subTest(name=name):
                path = self.model / name
                original = path.read_bytes()
                path.write_bytes(original + b' ')
                (self.model / self.shard).unlink()
                with self.assertRaisesRegex(ValueError, f'Checkpoint SHA-256 mismatch.*{name}'):
                    infer.verify_overlay_checkpoint(self.model)
                path.write_bytes(original)
                (self.model / self.shard).write_bytes(self.shard_data)

    def test_cli_fails_before_backend_import_for_every_overlay_mode(self):
        (self.model / self.shard).unlink()
        for flags in (('--h64-28',), ('--h64-english',), ('--h64-scale', '4'),
                      ('--amd-q2',), ('--amd-q2-h64',), ('--rtr',), ('--rtr28',)):
            with self.subTest(flags=flags):
                argv = ['infer.py', '--ids', '1', '--model', str(self.model), *flags]
                with patch.object(sys, 'argv', argv), redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as exc:
                        infer.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn('Cannot verify --model for expert overlays', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
