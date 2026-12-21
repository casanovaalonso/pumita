import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tools.lab7_data import LAYER, _arrays, _check_routes, _flatten, _sha, _vk_engine


class TestLab7Data(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.trace = Path(temporary.name) / "trace.npz"
        self.z = np.arange(2 * 3 * 768, dtype="<f4").reshape(2, 3, 768)
        self.ids = np.broadcast_to(np.arange(10, dtype="<i4"), (2, 3, 10)).copy()
        self.g = np.full((2, 3, 10), 0.316, dtype="<f4")

    def save(self):
        np.savez(self.trace, z=self.z, ids=self.ids, g=self.g)

    def test_flatten_preserves_document_major_row_order(self):
        self.save()
        batch = _arrays(self.trace, (2, 3))
        z, ids, gates = _flatten([batch, batch])
        self.assertEqual(z.shape, (12, 768))
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(z.device.type, "cpu")
        torch.testing.assert_close(z[3], torch.from_numpy(self.z[1, 0]))
        torch.testing.assert_close(z[6], torch.from_numpy(self.z[0, 0]))
        torch.testing.assert_close(gates[0], torch.from_numpy(self.g[0, 0]))

    def test_legacy_route_alignment_uses_pinned_binary(self):
        base = self.trace.parent
        legacy = base / 'build' / 'scale-dev'
        legacy.mkdir(parents=True)
        docs = [dict(id='doc', source='repo', domain='code', tokens=[1001, 1002, 1003])]
        config = legacy / 'input.json'
        config.write_text(json.dumps(dict(docs=docs)))
        data = np.zeros((3, 262144 + 28 * 20), dtype='<f4')
        route = 262144 + _vk_engine.MOE.index(LAYER) * 20
        data[1:, route:route+10] = self.ids[0, :-1]
        data[1:, route+10:route+20] = self.g[0, :-1]
        binary = legacy / '0.bin'
        data.tofile(binary)
        pin = base / 'results' / 'lab7' / 'inputs.json'
        pin.parent.mkdir(parents=True)
        alignment = dict(config=_sha(config), scores=[_sha(binary)], aligned_tokens=2)
        pin.write_text(json.dumps(dict(traces=dict(dev=dict(alignment=alignment)))))
        self.assertEqual(_check_routes(base, docs, self.ids[:1], self.g[:1]), alignment)
        data[0, 0] = 1.0
        data.tofile(binary)
        with self.assertRaisesRegex(ValueError, 'binary changed'):
            _check_routes(base, docs, self.ids[:1], self.g[:1])
        v2=legacy.with_name('scale-dev-v2')
        legacy.rename(v2)
        (v2/'input.json').write_text(json.dumps(dict(docs=docs,version=2)))
        with self.assertRaisesRegex(ValueError, 'binary changed'):
            _check_routes(base, docs, self.ids[:1], self.g[:1])
        data[0,0]=0
        data.tofile(v2/'0.bin')
        aligned=_check_routes(base, docs, self.ids[:1], self.g[:1])
        self.assertEqual(aligned,dict(alignment,config=_sha(v2/'input.json')))

    def test_rejects_wrong_document_shape(self):
        self.save()
        with self.assertRaises(ValueError):
            _arrays(self.trace, (3, 2))

    def test_rejects_nonfinite_activations(self):
        self.z[0, 0, 0] = np.nan
        self.save()
        with self.assertRaises(ValueError):
            _arrays(self.trace, (2, 3))

    def test_rejects_duplicate_expert_ids(self):
        self.ids[0, 0, 1] = self.ids[0, 0, 0]
        self.save()
        with self.assertRaises(ValueError):
            _arrays(self.trace, (2, 3))


if __name__ == "__main__":
    unittest.main()
