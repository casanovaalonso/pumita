"""CPU-only checks of fit provenance, slot ordering and Caldera v1 bytes."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_expert_placement as placement


class PlacementTests(unittest.TestCase):
    def test_distributed_profiles_match_measurements_and_inverse_index(self):
        base = Path(__file__).resolve().parents[1] / "results/qwen4-caldera"
        studies = json.loads((base / "placement-512.json").read_bytes())["experiments"]
        for variant in ("coactivation", "frequency"):
            raw = (base / f"h64-{variant}.prof").read_bytes()
            pairs = list(struct.iter_unpack("<HH", raw[20:40980]))
            self.assertEqual(raw, placement.profile_bytes(pairs))
            hashes = {study["summary"][f"{arm}_sha256"] for study in studies
                      for arm in ("control", "candidate") if study[arm] == variant}
            self.assertEqual(hashes, {sha256(raw).hexdigest()})

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "candidate.prof"
        # Equal heat interleaves the two clusters when ranking by frequency.
        ids = np.array([range(0, 16, 2), range(1, 16, 2)], dtype="<u2")
        raw = ids.tobytes()
        for layer in range(40):
            stem = self.root / f"layer-{layer:02}"
            stem.with_suffix(".ids").write_bytes(raw)
            record = dict(layer=layer, revision=placement.REVISION, tokens=2,
                          fit_sha256=placement.FIT_SHA256, ids_sha256=sha256(raw).hexdigest())
            stem.with_suffix(".json").write_text(json.dumps(record))
        constants = patch.multiple(placement, TOKENS=2, ROUTES_SHA256=sha256(raw * 40).hexdigest())
        constants.start()
        self.addCleanup(constants.stop)

    def test_frequency_control_only_changes_local_group_selection(self):
        result = placement.build(self.root, self.output, frequency_only=True)
        pairs = list(struct.iter_unpack("<HH", self.output.read_bytes()[20:40980]))
        self.assertEqual(pairs[:16], [(0, i) for i in range(16)])
        self.assertEqual(pairs[16], (1, 0))
        self.assertEqual(result["ordering"], "frequency")
        self.assertEqual(result["selected_pair_fraction"], result["frequency_pair_fraction"])

    def test_coactivation_groups_improve_over_frequency_and_roundtrip_caldera(self):
        summary = placement.build(self.root, self.output)
        self.assertAlmostEqual(summary["frequency_pair_fraction"], 24 / 56)
        self.assertEqual(summary["cluster_pair_fraction"], 1.)
        raw = self.output.read_bytes()
        self.assertEqual(len(raw), 81940)
        self.assertEqual(struct.unpack_from("<5I", raw), (1, 40, 256, 10240, 10240))
        pairs = list(struct.iter_unpack("<HH", raw[20:40980]))
        self.assertEqual(pairs[:8], [(0, i) for i in range(0, 16, 2)])
        self.assertEqual(pairs[8:16], [(0, i) for i in range(1, 16, 2)])
        self.assertEqual(pairs[16], (1, 0))  # next hot layer before cold experts
        self.assertEqual(set(pairs), {(l, e) for l in range(40) for e in range(256)})
        table = struct.unpack_from("<10240i", raw, 40980)
        self.assertEqual([table[256*l + e] for l, e in pairs], list(range(10240)))
        other = self.root / "another.prof"
        placement.build(self.root, other)
        self.assertEqual(raw, other.read_bytes())

    def test_rejects_nonfit_receipt_before_writing(self):
        receipt = self.root / "layer-35.json"
        record = json.loads(receipt.read_bytes())
        receipt.write_text(json.dumps(dict(record, fit_sha256="0" * 64)))
        with self.assertRaisesRegex(ValueError, "fit_sha256"):
            placement.build(self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_substituted_routes_even_with_updated_receipt(self):
        ids = self.root / "layer-39.ids"
        changed = np.arange(16, dtype="<u2").tobytes()
        ids.write_bytes(changed)
        receipt = ids.with_suffix(".json")
        record = json.loads(receipt.read_bytes())
        receipt.write_text(json.dumps(dict(record, ids_sha256=sha256(changed).hexdigest())))
        with self.assertRaisesRegex(ValueError, "pinned"):
            placement.build(self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_no_overwrite(self):
        self.output.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            placement.build(self.root, self.output)
        self.assertEqual(self.output.read_bytes(), b"existing")

    def test_rejects_invalid_permutation(self):
        pairs = [(l, e) for l in range(40) for e in range(256)]
        for bad in [[(0, 0)], [(40, 0)], [(39, 256)], []]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                placement.profile_bytes(pairs[:-1] + bad)
