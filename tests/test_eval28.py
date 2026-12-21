import math
from pathlib import Path
import sys
import json
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from eval28 import measure, routes, aggregate, score, top5, MOE, Engine


class Fake:
    def __init__(self):
        self.inputs=[]

    def step(self,token):
        self.inputs.append(token)
        for i in MOE:
            self.observer(i,list(range(10)),np.full(10,.316,dtype='f'))
        x=np.zeros(8,dtype='<f4')
        x[token]=math.log(2)
        return x


class TestEvaluation(unittest.TestCase):
    def test_alignment_and_replay(self):
        doc=dict(id='test',domain='a',source='x',tokens=[4,4,2])
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'scores'
            for original in (True,False):
                engine=Fake()
                result=score(engine,doc,file,original)
                self.assertEqual(engine.inputs,[1,4,4])
                metrics=aggregate(result['rows'])
                self.assertAlmostEqual(metrics['ppl'],9/2**(1/3))
                for k in ('kl','l1'):
                    self.assertEqual(metrics[k],0)
                for k in ('top1','top5','overlap'):
                    self.assertEqual(metrics[k],1)

    def test_kl_direction_and_ties(self):
        a=np.log([.5,.1,.1,.1,.1,.1])
        b=np.zeros(6)
        self.assertEqual(top5(a).tolist(),list(range(5)))
        self.assertAlmostEqual(measure(a,b,0)['kl'],.5*math.log(3)+.5*math.log(.6))
        self.assertAlmostEqual(measure(a,b+1e4,0)['nll'],math.log(6))

    def test_router(self):
        a=np.array([list(range(10))+[.3]*10])
        b=a.copy()
        b[0,:10]=b[0,:10][::-1]
        self.assertEqual(routes(a,b)[1][0],0)
        b[0,0]=42
        overlap,l1=routes(a,b)
        self.assertAlmostEqual(overlap[0],.9)
        self.assertAlmostEqual(l1[0],.6)

    def test_reject_incomplete_or_corrupt(self):
        self.assertEqual(len(MOE),28)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            info=dict(format='h64-v1',revision='8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07',
                      banks=[dict(layer=i,sha256='x') for i in MOE])
            engine=Engine.__new__(Engine)
            engine.position,engine.overlay,engine.mxfp8=0,{},False
            (folder/'layer5.bin').write_bytes(b'bad')
            for n in (27,28):
                (folder/'manifest.json').write_text(json.dumps(dict(info,banks=info['banks'][:n])))
                with self.assertRaises(ValueError):
                    engine.use_h64(folder)
                self.assertFalse(engine.overlay)
