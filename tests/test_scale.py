import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch,MagicMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from eval28 import validate,verify_record,sha,seal_record,read_record
from scale_capture import checked_batch,MOE
import english_sources


class Scaling(unittest.TestCase):
    def test_router_rebuild_keeps_pinned_calibration_provenance(self):
        from scale_bank import capture_engine
        import lab7_data
        files={'tekken.json':'a','params.json':'b','consolidated.safetensors.index.json':'c'}
        frozen=dict(weights={'model':'weights'},gpu='gpu',files=dict(files,router='old'))
        current=dict(frozen,files=dict(files,router='new'))
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'capture.json'
            path.write_text(json.dumps(dict(provenance=frozen)))
            with patch.dict(lab7_data.CAPTURE_PINS,{4:sha(path)}):
                self.assertEqual(capture_engine(4,path,current),frozen)
                with self.assertRaises(ValueError):
                    capture_engine(4,path,dict(current,weights={}))
                path.write_bytes(b'changed')
                self.assertEqual(capture_engine(4,path,current),current)

    def test_isolation(self):
        cal=dict(id='a',source='one',domain='math',tokens=list(range(1001,1020)))
        val=dict(id='b',source='two',domain='math',tokens=list(range(5000,5020)))
        validate([val],[cal])
        for doc in (dict(val,source='ONE'),dict(val,id='a'),dict(val,tokens=cal['tokens']),
                    dict(val,tokens=[1]+val['tokens']),dict(val,tokens=[4000]+cal['tokens']),
                    dict(val,domain='')):
            with self.assertRaises(ValueError):
                validate([doc],[cal])
        with self.assertRaises(ValueError):
            validate([val,dict(val,id='c')],[cal])

    def test_cache_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'reference'
            f.write_bytes(b'logits')
            doc=dict(id='a',source='repo',domain='code',tokens=[1234])
            binding=dict(mode='mx',model='1',config='2',document='3')
            raw={k:doc[k] for k in ('id','source','domain')}
            raw.update(rows=[dict(nll=2.0,kl=0.1,top1=1,top5=1.0,best=1234,
                                  seconds=0.1,overlap=1.0,l1=0.0)],
                       layers=[[1.0]*len(MOE),[0.0]*len(MOE)],cache=sha(f))
            record=seal_record(raw,binding)
            verify_record(record,binding,f,doc)
            for k in binding:
                with self.assertRaises(ValueError):
                    verify_record(record,{**binding,k:'other'},f,doc)
            with self.assertRaises(ValueError):
                verify_record(dict(raw,binding=binding),binding,f,doc)
            for changed in (dict(record,rows=[dict(raw['rows'][0],nll=3.0)]),
                            dict(record,layers=[[0.5]*len(MOE),raw['layers'][1]])):
                with self.assertRaisesRegex(ValueError,'checksum'):
                    verify_record(changed,binding,f,doc)
            for rows in ([{}], [dict(raw['rows'][0],top1=True)],
                         [dict(raw['rows'][0],seconds=0.0)]):
                with self.assertRaisesRegex(ValueError,'row'):
                    verify_record(seal_record(dict(raw,rows=rows),binding),binding,f,doc)
            with self.assertRaisesRegex(ValueError,'row'):
                verify_record(dict(record,rows=[dict(raw['rows'][0],kl=float('nan'))]),binding,f,doc)
            with self.assertRaisesRegex(ValueError,'layers'):
                verify_record(seal_record(dict(raw,layers=[[1],[0]]),binding),binding,f,doc)
            path=Path(tmp)/'duplicate.json'
            path.write_text('{"rows":[],"rows":[]}')
            with self.assertRaisesRegex(ValueError,'Duplicate key'):
                read_record(path)
            f.write_bytes(b'altered')
            with self.assertRaises(ValueError):
                verify_record(record,binding,f,doc)

    def test_trace_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            layers={}
            for i in MOE:
                path=folder/f'{i}.npz'
                path.write_bytes(b'sample')
                layers[i]=sha(path)
            (folder/'capture.json').write_text(json.dumps(dict(identity='a',layers=layers)))
            checked_batch(folder,'a')
            with self.assertRaises(ValueError):
                checked_batch(folder,'b')
            path.write_bytes(bytes(6))
            with self.assertRaises(ValueError):
                checked_batch(folder,'a')

    def test_corrupt_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            expected=folder/'expected'
            expected.write_bytes(b'ok')
            bad,good=MagicMock(),MagicMock()
            for item,body in ((bad,b'corrupt'),(good,b'ok')):
                item.__enter__.return_value=item
                item.status_code=200
                item.iter_content.return_value=[body]
            with patch.object(english_sources,'DATA',folder),patch.object(english_sources,'sleep'), \
                 patch.object(english_sources,'SOURCES',{'docs':('file',sha(expected))}), \
                 patch.object(english_sources.requests,'get',side_effect=[bad,good]) as get:
                english_sources.fetch('docs')
                self.assertEqual(get.call_args.kwargs['headers'],{})
                self.assertEqual((folder/'docs.parquet').read_bytes(),b'ok')
