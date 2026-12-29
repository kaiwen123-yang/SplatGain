import unittest
import torch
from splatgain.v7_restore_action import rank,distance
from splatgain.v7_factorial import mismatch
from splatgain.v7_static import conditional,masks
from splatgain.v7_system import conditional as original
from splatgain.v7_subsets import masks as reference


class Action(unittest.TestCase):
    def test_equal_counts(self):
        torch.manual_seed(99)
        a=torch.rand(5,270)>.62
        a[0]=False
        a[2]=True
        for score in (torch.rand(a.shape),torch.ones(a.shape)):
            i,x=rank(a,score)
            self.assertTrue(a[i,x].all())
            self.assertEqual(len(i),len(set((i*270+x).tolist())))
            self.assertTrue(torch.equal(torch.bincount(i,minlength=5),a.sum(1).clamp_max(128)))

    def test_consistent_evaluation(self):
        torch.manual_seed(9412)
        v=torch.rand(8,256,8,5)
        torch.testing.assert_close(mismatch(v)[...,0],distance(v[...,0,:],v[...,7,:]))

    def test_cache_values(self):
        def make(*dims):
            return torch.rand(4,77,*dims)
        b=dict(J=make(12,6),A=make(12),B=make(12),before=make(12),obs=make(12),
               resid=make(),match=make()>.2,L=make(6))
        terms=make(12),make(12),make(),make(),make()
        x=make(6)
        torch.testing.assert_close(masks(x),reference(x))
        for left,right in zip(conditional(b,terms,x),original(b,terms,x),strict=True):
            torch.testing.assert_close(left,right,atol=0.,rtol=0.)


if __name__=="__main__":
    unittest.main()
