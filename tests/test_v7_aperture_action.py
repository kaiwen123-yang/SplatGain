"""Only synthetic optical examples. No object or held measurements."""
import unittest
import numpy as np
import torch
from splatgain.v7_aperture_action import shift,retire,choose


class Actions(unittest.TestCase):
    def test_pose(self):
        q=np.tile(np.eye(4),(2,1,1))
        q[1,:2,:2]=[[0.,-1.],[1.,0.]]
        x=torch.tensor([[2.,0.,0.,0.,0.,0.],[1.,0.,0.,0.,0.,.5]])
        a=shift(q,x)
        np.testing.assert_allclose(a[:,:3,3],[[.015,0.,0.],[0.,.01,0.]])
        for v in a:
            np.testing.assert_allclose(v[:3,:3].T@v[:3,:3],np.eye(3),atol=1.e-10)

    def test_shared_average(self):
        g=torch.zeros(5,14)
        g[:,10]=.5
        # Two copies of the same vote from camera 0 and one opposite vote
        # from camera 1 cancel in this case.
        b=dict(addresses=torch.tensor([[[1],[1]],[[1],[3]]]),previous=torch.ones(2,2,4,2,1))
        decision=dict(cause=torch.zeros(2,2,4,4),old=torch.tensor([[[-.5],[-.5]],[[.5],[0.]]]))
        self.assertTrue(torch.equal(retire(g,b,decision),g))

    def test_diagonal(self):
        y,x=torch.meshgrid(torch.arange(16),torch.arange(16),indexing="ij")
        b=dict(px=(y*16+x).reshape(1,4,64).int(),levels=torch.zeros(1,4,64,16))
        b["levels"][...,2]=1.
        logits=torch.zeros(1,4,64,3)
        logits[...,0]=7.
        for i in (5*16+5,11*16+11):
            b["levels"].view(-1,16)[i,5]=2.
            logits.view(-1,3)[i,1]=15.
        frames,pixels,z,weight=choose(b,dict(layer=logits),16,16,"focus",cap=16)
        self.assertTrue(torch.equal(pixels,torch.tensor([[85,136,187]])))
        self.assertTrue(torch.equal(z,torch.tensor([[2.,1.,2.]])))
        logits[...,1]=-10.
        self.assertEqual(len(choose(b,dict(layer=logits),16,16,"focus",cap=16)[0]),0)


if __name__=="__main__":
    unittest.main()
