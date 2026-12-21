"""Observed-ray guard and eligibility invariants. No map access."""
from types import SimpleNamespace
from unittest.mock import patch
import os,unittest
import numpy as np
import torch
with patch.dict(os.environ,{k:os.getenv(k,".") for k in ("DATA","COR","BASE","VR","VQ","VS","VP","OLD","LAST","PREV","PRIOR","V3O")}):
    from experiments.v3t_guarded import check_pixels
    from experiments.v3t_verify import verdict

class Extra(unittest.TestCase):
    def test_guard_uses_each_region(self):
        group={'uv':torch.tensor([[0,0],[1,0],[2,0],[3,0]])}
        panel={'groups':[group,group]}
        view=SimpleNamespace(depth=np.array([[1.,2.,2.,2.]]))
        def response(bits,cost):
            return [{'good':torch.tensor(bits,dtype=torch.bool),'loss':torch.tensor(cost)}]*2
        def ok(bits,cost):
            x=response([False,False,True,True],[.2,.2,.01,.01])
            with patch('experiments.v3t_guarded.samples',side_effect=[x,response(bits,cost)]):
                return check_pixels(panel,None,view,view,None,None)
        self.assertTrue(ok([True,False,True,True],[.05,.2,.01,.01]))
        self.assertFalse(ok([True,False,True,False],[.0,.01,.01,.02]))
        self.assertFalse(ok([True,False,True,True],[.0,.0,.02,.02]))
        self.assertFalse(ok([False,False,True,True],[.2,.2,.01,.01]))
        self.assertFalse(check_pixels(None,None,None,None,None,None))
    def test_cannot_substitute_secondary_measures(self):
        metrics=[dict(split='dev',arm='selective',edge10_pct=3),dict(split='dev',arm='snet',edge10_pct=2)]
        edge=[dict(split='dev',control='snet',region='interior',harm_delta_pp=-.1)]
        gold=[dict(arm='selective',control=c,stable=1,split='dev',metric='ok10_pct') for c in ['ddd','pool']]
        self.assertEqual(verdict(metrics,edge,gold)['all_criteria'],1)
        gold[1]['stable']=0
        self.assertEqual(verdict(metrics,edge,gold)['all_criteria'],0)
        gold[1]['stable']=1
        edge[0]['harm_delta_pp']=0
        self.assertEqual(verdict(metrics,edge,gold)['all_criteria'],0)

if __name__=='__main__':unittest.main()
