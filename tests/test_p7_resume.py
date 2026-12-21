import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import p7_lab as lab
import p7_journal as journal
from p7 import Recipe


class Resume(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.records=self.root/'pending'
        rng=torch.Generator().manual_seed(1)
        self.weights=[tuple(torch.randn(64,64,generator=rng)*.1 for _ in range(2))
                      for i in range(3)]
        self.cal=(torch.randn(3,64,generator=rng),torch.tensor([[0,1],[0,2],[1,2]]),
                  torch.full((3,2),.5))
        self.recipe=Recipe(sweeps=2,kernel_budget=1)
        self.proj=(torch.ones(64),torch.eye(64))

    def build(self,name):
        dest=self.root/name
        dest.mkdir()
        return lab.build(dest,self.cal,self.weights.__getitem__,self.recipe,'cpu','fixture',
                         shapes=((64,64),)*2,count=3,proj=self.proj,checkpoint=self.records)

    def test_resume_after_expert_and_p5_interruptions(self):
        with patch.object(lab,'expert',side_effect=[lab.expert(*self.weights[0],self.cal[0][:2],
                self.cal[2][:2,0],self.recipe,(None,None),0),InterruptedError()]):
            with self.assertRaises(InterruptedError):
                self.build('attempt1')
        self.assertTrue((self.records/'e0.rec').exists())
        original=journal.Journal.proposal
        def stop(j,i,step,parts,generate):
            if i==1 and step==1:
                raise InterruptedError()
            return original(j,i,step,parts,generate)
        with patch.object(journal.Journal,'proposal',stop),patch.object(lab,'expert',wraps=lab.expert) as enc:
            with self.assertRaises(InterruptedError):
                self.build('attempt2')
            self.assertEqual(enc.call_count,2)
        proposal=self.records/'p0-1.rec'
        changed=proposal.stat().st_mtime_ns
        with patch.object(lab,'expert',side_effect=AssertionError('recomputed')):
            resumed=self.build('resumed')
        self.assertEqual(resumed['reused_experts'],3)
        self.assertEqual(proposal.stat().st_mtime_ns,changed)
        self.records=self.root/'fresh'
        clean=self.build('fresh-bank')
        for k in ('bank','audit','tables','seeds'):
            self.assertEqual(resumed[k],clean[k])

    def test_reject_stale_or_damaged_expert(self):
        self.build('original')
        self.recipe=Recipe()
        with self.assertRaisesRegex(ValueError,'another run'):
            self.build('wrong')
        self.recipe=Recipe(sweeps=2,kernel_budget=1)
        (self.records/'e1.rec').write_bytes(b'truncated')
        with self.assertRaisesRegex(ValueError,'Corrupt'):
            self.build('bad')

    def test_exclusive_and_incremental_results(self):
        with journal.exclusive(self.root):
            with self.assertRaises(RuntimeError), journal.exclusive(self.root):
                pass
        with journal.exclusive(self.root):
            rows=[dict(key='control',metrics=dict(relative_l2=.2))]
            lab.publish(self.root,rows)
            rows.append(dict(key='better',metrics=dict(relative_l2=.1)))
            lab.publish(self.root,rows)
        self.assertEqual(len(list(self.root.glob('ranking-*.json'))),2)
        self.assertEqual(lab.read(self.root/'metrics-better.json')['improvement_pct'],50)
