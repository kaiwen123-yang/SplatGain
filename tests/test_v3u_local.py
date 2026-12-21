import unittest
import torch
from types import SimpleNamespace
from splatgain.v3u_local import combine,contribution,review,charge

class LocalEdits(unittest.TestCase):
    def setUp(self):
        self.d=torch.full((102,),-1,dtype=torch.long)
        self.d[:32]=0
        self.valid=torch.ones(102,6,dtype=torch.bool)

    def test_three_disjoint_switches(self):
        a,b,c=[self.d.clone() for _ in range(3)]
        a[0],a[32]=-1,1
        b[1]=2
        c[2],c[3],c[4]=4,5,-1
        p,ok=combine(self.d,(a,b,c),self.valid)
        self.assertEqual(len(torch.unique(p,dim=0)),8)
        self.assertTrue(ok.all())
        self.assertTrue(all(charge(r)==64 for r in p))
        self.assertTrue(torch.equal(p[0],self.d))
        self.assertTrue((p[7][[0,1,2,3,4,32]]==torch.tensor([-1,2,4,5,-1,1])).all())
        b[0]=1
        with self.assertRaises(AssertionError):combine(self.d,(a,b,c),self.valid)

    def test_infeasible_and_unchanged(self):
        a=self.d.clone()
        a[0]=1
        _,ok=combine(self.d,(self.d,a,self.d),self.valid)
        self.assertEqual(ok.nonzero().flatten().tolist(),[0,2])
        self.valid[0,1]=False
        with self.assertRaises(AssertionError):combine(self.d,(self.d,a,self.d),self.valid)

    def test_birth_mass_follows_actual_parent(self):
        p=SimpleNamespace(x={'ids':torch.arange(204)})
        g={'field':torch.empty(205,1)}
        r=dict(ids=torch.tensor([[0,1,204,205]]),hit=torch.tensor([True]),a=torch.tensor([.8]),
               winner=torch.tensor([205]),w=torch.tensor([[.2,.1,.1,.6]]))
        w,win=contribution(p,g,r,dict(children=[1],parents=torch.tensor([8])))
        self.assertAlmostEqual(float(w[0,0]),.24,6)
        self.assertAlmostEqual(float(w[0,4]),.48,6)
        self.assertAlmostEqual(float(w.sum()),.72,6)
        self.assertEqual(int(win),4)

    def test_undo_reallocates_without_new_writes(self):
        a=self.d.clone()
        a[3]=2
        delta=torch.zeros(102,2)
        delta[:32,1]=.1
        delta[3,1]=.01
        d,_=review(None,None,a,self.d,None,delta,False)
        k,m=review(None,None,a,self.d,None,delta,True)
        self.assertEqual(int(d[3]),2)
        self.assertEqual(int(k[3]),-1)
        self.assertEqual(charge(k),48)
        self.assertEqual(m['extra_drop'],1)
        self.assertTrue(((k==a)|(k<0)).all())
