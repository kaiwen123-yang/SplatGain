import unittest
import torch
from splatgain.v3w_dense import pack
from splatgain.v3w_field import admission, orient, deposit, make


class TestField(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_disjoint(self):
        for stride in (1,2,3,4,5,6,8):
            ids,keep = admission(torch.arange(7),stride)
            for i,j in zip(ids,keep):
                self.assertEqual(len(i[j].unique()),int(j.sum()))

    def test_normal(self):
        n = torch.nn.functional.normalize(torch.randn(200,3),dim=-1)
        w,x,y,z = orient(n).T
        axis = torch.stack([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)],1)
        torch.testing.assert_close((axis*n).sum(-1).abs(),torch.ones(200))

    def test_visible_history(self):
        d = torch.ones(5,120,160)*1.5
        c = torch.full((5,120,160,3),.4)
        T = torch.eye(4).repeat(5,1,1)
        K = torch.tensor([[131.25,0.,79.625],[0.,131.25,59.625],[0.,0.,1.]])
        d[1] += .017
        root = pack(d,c,T,K)
        g,_ = make(root,batch=2)
        h,_ = make(root,batch=5)
        torch.testing.assert_close(g,h,atol=1.e-6,rtol=0.)
        f,_ = make(root,feedback=False)
        self.assertGreater(float((g[:,:3]-f[:,:3]).abs().max()),0.)
        self.assertTrue(torch.equal(g[:,3:],f[:,3:]))
        self.assertTrue((g[:,7:10]>0).all())

    def test_local_buffer(self):
        vote = torch.tensor([[[.8,.2],[.4,.6]]],requires_grad=True)
        sample = dict(prior=torch.tensor([[[0,1],[0,2]]]),share=vote,shift=torch.ones(1,2,3))
        update = deposit(sample,None,1,index=torch.tensor([0,-1,-1]))
        torch.testing.assert_close(update[0,3],torch.tensor(1.2))
        update.sum().backward()
        self.assertTrue(torch.equal(vote.grad[:,:,1],torch.zeros(1,2)))
