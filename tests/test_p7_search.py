import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import p7


class Search(unittest.TestCase):
    def test_matched_matrix(self):
        import json
        path=Path(__file__).resolve().parents[1]/'docs/p7-example.json'
        rows=json.loads(path.read_bytes())
        recipes=[p7.Recipe.parse(row) for row in rows]
        self.assertEqual(len(recipes),len(set(recipes)))
        self.assertIn(p7.Recipe(w2_bits=6),recipes)
        p4=next(r for r in rows if r.get('permute') and 'rotations' not in r)
        self.assertIn(dict(p4,rotations=4),rows)
        self.assertEqual({(r.random_orders,r.swaps) for r in recipes if r.permute},
                         {(p4['random_orders'],p4['swaps'])})

    def test_identity_wins_after_seed_search_without_reencoding_candidates(self):
        w1=torch.ones(128,64)
        w2=torch.zeros(64,128)
        w2[:,0]=1
        x=torch.ones(1,64)
        g=torch.ones(1)
        identity=torch.arange(128)
        reverse=identity.flip(0)
        recipe=p7.Recipe(w1_bits=6,w2_bits=6,rotations=4,permute=True)
        tables=(object(),object())
        calls=Counter()
        decoded={}
        seeds=recipe.seeds

        def encode(w,inputs,g,seed,table,recipe):
            if table is tables[0]:
                calls['w1']+=1
                decoded['w1']=w
                return 'w1'
            order='identity' if w[0,0]==1 else 'reverse'
            key=(order,seed)
            calls[key]+=1
            q=w.clone()
            q*=({'identity':{0:3,seeds[-1]:1},'reverse':{0:2}}[order].get(seed,4))
            decoded[key]=q
            return key

        def choose(w1,w2,x,score,*_):
            self.assertLess(score(reverse),score(identity))
            score(reverse)
            return reverse

        with (patch.object(p7,'encode',side_effect=encode),
              patch.object(p7,'unpack',side_effect=lambda blob,*_:decoded[blob]),
              patch.object(p7.p3,'rotate',side_effect=lambda tensor,seed:tensor),
              patch.object(p7.p4,'choose',side_effect=choose)):
            blobs,audit=p7.expert(w1,w2,x,g,recipe,tables,0)
        self.assertEqual(audit['order'],identity.tolist())
        self.assertEqual(audit['seeds'],[0,seeds[-1]])
        self.assertEqual(audit['initial'],0)
        self.assertEqual(blobs,('w1',('identity',seeds[-1])))
        self.assertEqual(calls,{'w1':1,**{
            (order,seed):1 for seed in seeds for order in ('identity','reverse')
        }})

    def test_permuted_record_preserves_both_codecs(self):
        generator=torch.Generator().manual_seed(7)
        w=torch.randn(128,64,generator=generator)
        x=torch.randn(3,64,generator=generator)
        g=torch.ones(3)
        order=torch.randperm(128,generator=generator)
        for bits in (0,6):
            with self.subTest(bits=bits):
                recipe=p7.Recipe(w1_bits=bits)
                table=p7.p2.table(bits,7,w.device) if bits else None
                blob=p7.encode(w,x,g,0,table,recipe)
                reordered=p7._permute_record(blob,order,w.shape)
                self.assertEqual(reordered,p7.encode(w[order],x,g,0,table,recipe))


if __name__=='__main__':
    unittest.main()
