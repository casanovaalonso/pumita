import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from lab7 import Search, variants, ranking, trial, save, digest


class Experiment(unittest.TestCase):
    def test_control_first_unique(self):
        self.assertEqual(variants([{'router': True}, {}, {'router': True}]),
                         [Search(), Search(router=True)])
        for rows in ([], [{'steps': True}], [{'router': 1}], [{'pairs': -1}], ['foo']):
            with self.assertRaises(ValueError):
                variants(rows)

    def test_sign_and_rank(self):
        searches = [Search(), Search(0), Search(router=True)]
        rows = [dict(search=asdict(s), metrics=dict(relative_l2=e))
                for s, e in zip(searches, [0.4, 0.6, 0.2])]
        ordered = ranking(rows)
        self.assertEqual(ordered[0]['improvement_pct'], 50)
        self.assertAlmostEqual(ordered[-1]['improvement_pct'], -50)

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = dict(key=folder.name, search=asdict(Search()), sha256='correct')
            path = folder/(Search().label+'.json')
            save(path, dict(row=row, digest=digest(row)))
            args = (folder, Search(), None, None, None, None, None, None)
            self.assertEqual(trial(*args, 'correct'), row)
            with self.assertRaises(ValueError):
                trial(*args, 'wrong')
            save(path, dict(row=row, digest='wrong'))
            with self.assertRaises(ValueError):
                trial(*args, 'correct')

    def test_control_mismatch_never_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            def fake(path, *args):
                path.write_bytes(b'wrong')
                return {}
            with patch('lab7_bank.build', side_effect=fake), patch('lab7_score.mix') as mix:
                with self.assertRaisesRegex(ValueError, 'baseline differs'):
                    trial(Path(tmp), Search(), None, None, None, None, None, None, 'expected')
                mix.assert_not_called()
            self.assertFalse(list(Path(tmp).iterdir()))
