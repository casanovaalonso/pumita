import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import long_run as job


def fixture(ppl,kl):
    import math
    v=dict(nll=math.log(ppl),kl=kl,tokens=128)
    return dict(metrics={k:v for k in ('all','code','docs','general','math')},
                documents=[dict(id=str(j),metrics=v) for j in range(16)])


class SearchTest(unittest.TestCase):
    def test_paired(self):
        old=fixture(10,.2)
        new=fixture(10,.18)
        result=job.compare(old,new)
        self.assertAlmostEqual(result['ppl_pct'],0)
        self.assertAlmostEqual(result['kl_pct'],-10)
        self.assertTrue(job.advances(result))
        new['documents'].reverse()
        with self.assertRaises(ValueError):
            job.compare(old,new)

    def test_gate(self):
        for a,b,expected in [(-.5,-.3,False),(-2,1.1,False),(.2,-1.2,True),(-2,.7,True)]:
            self.assertEqual(job.advances(dict(kl_pct=a,ppl_pct=b)),expected)

    def test_staged(self):
        for better in (False,True):
            def case(n,s):
                return fixture(10,.16 if better and s==16 and n>=16 else .2)
            with tempfile.TemporaryDirectory() as tmp, patch.object(job,'LOG',Path(tmp)), \
                    patch.object(job,'summary',return_value=fixture(10,.2)), \
                    patch.object(job,'run_case',side_effect=case) as run:
                job.run()
                calls=[c.args for c in run.call_args_list]
                self.assertEqual(calls,[(16,4),(4,16),(16,16)]+([(64,16)] if better else []))
                self.assertEqual(job.read(Path(tmp)/'status.json')['x64'],better)
