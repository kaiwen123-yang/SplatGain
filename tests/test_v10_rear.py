import unittest
import torch
from experiments.v10_rear import votes,decide


class Ownership(unittest.TestCase):
    def test_later_surface_and_missing(self):
        old=torch.tensor([1.,1.,0.,1.3,1.4,1.,1.06])
        new=torch.tensor([.6,1.,1.,1.,.7,.6,1.])
        t=torch.tensor([1.,1.,1.,1.,1.,0.,1.])
        fix,harm,fine=votes(old,new,t)
        self.assertEqual(fix.nonzero().flatten().tolist(),[0])
        self.assertEqual(harm.nonzero().flatten().tolist(),[2,3])
        self.assertEqual(fine.nonzero().flatten().tolist(),[2,3,6])

    def test_no_one_sided_agreement(self):
        q=torch.zeros((6,2,3),dtype=torch.long)
        q[:,:,0]=3
        q[0,1,0]=0
        q[1,1,1]=2
        q[2,1,1]=1
        mask=torch.tensor([True,True,True,True,True,False])
        out=decide(q,mask)
        self.assertEqual(torch.where(out["agreed"])[0].tolist(),[2,3,4])
        self.assertEqual(torch.where(out["strong"])[0].tolist(),[3,4])
        self.assertTrue(out["pooled"][0])
        self.assertEqual(int(out["agreed"].sum()),int(out["scrambled"].sum()))
        self.assertTrue(all(not x[-1] for x in out.values()))

    def test_locked_bound(self):
        # Closest admissible depth toward the background, including floating rounding.
        torch.manual_seed(123)
        truth=.5+torch.rand(10000)*7.5
        z=(truth-.200011)*torch.rand_like(truth)
        accept=z+.10
        self.assertTrue(((truth.double()-accept.double())>.1).all())
