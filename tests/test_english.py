"""Local integration checks for the English public-data experiment."""
from pathlib import Path
import sys
import json
import unittest
from collections import Counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from capture28 import ENGLISH, OUT, documents


@unittest.skipUnless((ENGLISH/'sources.json').exists(),'Run tools/prepare_english.py first')
class TestEnglish(unittest.TestCase):
    def test_partitions(self):
        cal=documents(ENGLISH)
        dev=json.loads((ENGLISH/'dev.json').read_bytes())
        self.assertNotEqual(OUT,ENGLISH)
        self.assertEqual(len(cal),9)
        self.assertTrue(all(len(d['tokens'])==384 for d in cal))
        self.assertEqual(Counter(d['domain'] for d in cal),dict(code=3,docs=2,math=2,general=2))
        self.assertTrue(all(len(d['tokens'])==128 for d in dev))
        self.assertEqual(Counter(d['domain'] for d in dev),dict(code=4,docs=4,math=4,general=4))
        self.assertEqual(len({d['source'] for d in cal+dev}),25)
        def shingles(docs):
            return {tuple(d['tokens'][i:i+8]) for d in docs for i in range(len(d['tokens'])-7)}
        self.assertFalse(shingles(cal)&shingles(dev))

    def test_manifest(self):
        info=json.loads((ENGLISH/'sources.json').read_bytes())
        self.assertEqual(set(info['files']),{'docs','math','general'})
        self.assertEqual(len(info['rows']),25)
        for d in info['rows']:
            self.assertEqual(d['language'],'en')
            self.assertEqual(d['sha256']!=d['raw_sha256'],d['domain']=='code')
            self.assertIn(d['file'],info['files'])
            self.assertIn('/resolve/',info['files'][d['file']]['url'])
