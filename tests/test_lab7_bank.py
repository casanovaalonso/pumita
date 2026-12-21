import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from tools import lab7_bank as bank
from tools.p1 import Search, expert


class Lab7Bank(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        geometry = patch.multiple(bank, EXPERTS=11, SIZE=2304, SHAPES=((64, 64), (64, 64)))
        geometry.start()
        self.addCleanup(geometry.stop)
        gen = torch.Generator().manual_seed(7)
        self.matrices = [torch.randn((64, 64), generator=gen) for _ in range(2)]
        self.z = torch.randn((2, 64), generator=gen)
        self.ids = torch.arange(10).repeat(2, 1)
        self.g = torch.full((2, 10), 0.316)

    def test_build_and_random_access(self):
        path = self.root / 'layer7.bin'
        search = Search(1, router=True)
        args = (path, (self.z, self.ids, self.g), lambda i: self.matrices, search, 'cpu')
        report = bank.build(*args)
        self.assertEqual(report['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(report['counts'], [2] * 10 + [0])
        self.assertEqual(report['uncalibrated'], 1)
        with bank.packed_bank(path, 'cpu') as read:
            for i, x, coeff in [(10, self.z[:0], self.g[:0, 0]), (1, self.z, self.g[:, 1])]:
                for got, (expected, _) in zip(read(i), expert(*self.matrices, x, coeff, search)):
                    torch.testing.assert_close(got, expected, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                read(-1)
        with self.assertRaises(FileExistsError):
            bank.build(*args)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError), bank.packed_bank(path, 'cpu'):
            self.fail('Opened a truncated bank')

    def test_failed_build_removes_partial_output(self):
        path = self.root / 'layer7.bin'

        def weights(i):
            if i == 1:
                raise RuntimeError('synthetic failure')
            return self.matrices

        with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
            bank.build(path, (self.z, self.ids, self.g), weights, Search(0), 'cpu')
        self.assertEqual(list(self.root.iterdir()), [])

    def test_original_shard_verification(self):
        model = self.root / 'model'
        model.mkdir()
        shard = 'weights.safetensors'
        tensors = {}
        for i in range(bank.EXPERTS):
            for m in (1, 2):
                key = f'layers.7.experts.{i}.w{m}.weight'
                tensors[key] = torch.full((64, 32), 0x22, dtype=torch.uint8)
                tensors[key + '_scale'] = torch.full((64, 2), 127, dtype=torch.uint8)
        save_file(tensors, model / shard)
        index = model / 'consolidated.safetensors.index.json'
        index.write_text(json.dumps({'weight_map': dict.fromkeys(tensors, shard)}))
        manifest = self.root / 'results/domain/model_sha256.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({shard: hashlib.sha256((model / shard).read_bytes()).hexdigest()}))
        with patch.object(bank, 'MODEL', model):
            with bank.originals(self.root, 'cpu') as read:
                for w in read(4):
                    torch.testing.assert_close(w, torch.ones((64, 64)))
            manifest.write_text(json.dumps({shard: '0' * 64}))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'), bank.originals(self.root, 'cpu'):
                self.fail('Opened an unverified shard')
