import io
from contextlib import redirect_stdout, ExitStack
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import ldlq_eval as ev
import ldlq_report as report
import ldlq_runtime as runtime
import ldlq_tasks as tasks
from ldlq_checks import cpu_states, N


class Fake:
    def __enter__(self):
        return self

    def __exit__(self,*args):
        pass

    def reset(self):
        self.position=0

    def step(self,token,head=True):
        if self.position>=8192:
            raise ValueError('end')
        self.position+=1
        if self.observer is not None:
            for i in ev.MOE:
                self.observer(i,list(range(10)),np.full(10,.316,dtype='f'))
        if head:
            x=np.zeros(16,dtype='<f4')
            x[token]=1
            return x


class TestValidation(unittest.TestCase):
    def test_quality_resume_and_reject_corruption(self):
        docs=[dict(id='case',domain='docs',source='a',tokens=[7,4,3])]
        with tempfile.TemporaryDirectory() as tmp, patch.object(ev,'RUN',Path(tmp)), \
                patch.object(report,'RUN',Path(tmp)),patch.object(ev,'open_engine',lambda _:Fake()), \
                patch.object(ev.shutil, 'disk_usage') as disk, \
                redirect_stdout(io.StringIO()):
            # The fake engine writes 16 logits. Exercise both sides of the
            # production disk guard independently of space on the test host.
            required = (6 << 30) + 1050816 * len(docs[0]['tokens'])
            disk.return_value = SimpleNamespace(free=required-1)
            with self.assertRaisesRegex(OSError, 'Insufficient free disk'):
                ev.evaluate('dev',docs,'x')
            self.assertFalse((Path(tmp)/'dev/0.bin').exists())
            disk.return_value = SimpleNamespace(free=required)
            ev.evaluate('dev',docs,'x')
            ev.evaluate('dev',docs,'x')
            self.assertIn('1.0000',(Path(tmp)/'report.md').read_text(encoding='utf8'))
            self.assertEqual(ev.read(Path(tmp)/'dev-quality.json')['ldlq_minus']['rtr']['all']['delta_kl'],0)
            (Path(tmp)/'dev/0.bin').write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                ev.evaluate('dev',docs,'x')

    def test_refuse_partial_overlay(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            folder=Path(tmp)
            for name in ('model.json','freeze.json'):
                ev.save(folder/name,dict(config=ev.read(runtime.LAB)['inputs']))
            with self.assertRaises((ValueError,KeyError)):
                runtime.load_banks(stack,folder)

    def test_symbol_history(self):
        blob=bytes([0xe4])*(N//4)
        states=cpu_states(blob)
        state=0
        for i,v in enumerate(states[:130]):
            if i%64==0:
                state=0
            state=(4*state+i%4)%4096
            self.assertEqual(state,v)

    def test_extractors_and_pending(self):
        self.assertEqual(tasks.number('Solution\n#### -1,200.0'),-1200)
        self.assertIsNone(tasks.number('#### 3 dollars'))
        self.assertEqual(tasks.code('~~~python\ndef foo(): pass\n~~~'),'def foo(): pass')
        rows={m:[dict(id=k+'-0',truncated=False,result='pass') for k in ('GSM8K','HumanEval')] for m in ev.MODES}
        rows['ldlq'][1]['result']='pending'
        result=report.functional(rows)
        self.assertIsNone(result['HumanEval']['scores']['ldlq']['accuracy'])
        self.assertFalse(result['HumanEval']['ldlq_minus'])
        self.assertEqual(result['GSM8K']['ldlq_minus']['mx']['ci95'],[0.,0.])


if __name__=='__main__':
    unittest.main()
