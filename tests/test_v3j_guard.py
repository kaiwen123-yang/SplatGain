import unittest
import torch
from experiments.v3j_guard import review
from splatgain.v3j_visibility import evidence,decide


class Confirmation(unittest.TestCase):
    def test_unseen_or_unsupported_never_gets_removed(self):
        base=torch.zeros(4,15)
        base[:,3]=1
        base[:,2]=1
        base[:,14]=torch.tensor([2,2,1,2])
        base[3,0]=1000
        alt=torch.zeros(4,6)
        alt[:,2]=torch.tensor([1.07,1.2,1.07,1.07])
        K=torch.tensor([[100,0,320],[0,100,240],[0,0,1.]])
        out,_,revoked=review(base,alt,torch.eye(4),torch.tensor([1,1,-1,1]),torch.zeros(6),
            torch.zeros(4,7),torch.eye(4),K,torch.zeros(480,640,3),torch.full((480,640),1.07))
        self.assertEqual(revoked,1)
        self.assertEqual(out[:,14].tolist(),[1,2,1,2])
        torch.testing.assert_close(out[1:],base[1:])

    def test_colour_cannot_override_measured_coverage(self):
        candidates=torch.zeros(2,2,8,7)
        candidates[...,:4]=.95
        candidates[...,4]=2.
        candidates[...,5]=.2
        candidates[...,6]=1.
        candidates[0,1,3,5]=.7
        candidates[0,1,3,4]=1.5
        x,w,c=evidence(candidates)
        self.assertEqual(x.shape[-1],74)
        for logits in (None,torch.rand(2,2,16)):
            _,z,valid,visible=decide(candidates,w,c,logits)
            self.assertTrue(visible.all())
            self.assertEqual(int(valid.sum()),1)
            self.assertAlmostEqual(z[0,1].item(),1.5,places=5)
            self.assertTrue((z[~valid]==0.).all())
