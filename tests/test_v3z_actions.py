import unittest
import torch
from splatgain.v3z_actions import (move,project,tile,skew,observations,sensor,emit,old_edits,alter,apply)
from splatgain.v3w_dense import pack


class ActionTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.K = torch.tensor([[130.,0.,79.625],[0.,130.,59.625],[0.,0.,1.]])
        self.T = torch.eye(4)
        z = torch.full((1,120,160),1.8)
        rgb = torch.full((1,120,160,3),.4)
        d = pack(z,rgb,self.T[None],self.K)
        g = torch.zeros((1,14))
        g[0,2] = 1.70
        g[0,3] = g[0,10] = 1.
        self.s = sensor(d,0,g,self.T)

    def test_rotation(self):
        x = torch.tensor([.02,.03,.04,.06,.07,.08],dtype=torch.double)
        T = move(self.T.double(),x,limit=False)
        torch.testing.assert_close(T[:3,:3],torch.linalg.matrix_exp(skew(x[3:])))
        torch.testing.assert_close(T[:3,3],x[:3])
        a = torch.zeros(6,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda z:move(T,z),(a,)))

    def test_occlusion_and_shift(self):
        s = self.s
        args = s.rgb,s.depth-.10,torch.ones_like(s.depth)
        entry = old_edits(s,args)
        g = alter(s.field,entry,s.depth.new_ones(192))
        self.assertAlmostEqual(float(g[0,2]),1.80,places=5)
        self.assertLess(float(g[0,10]),1.)
        s.field[0,2] = 2.05
        entry = old_edits(s,(s.rgb,s.depth+.25,args[2]))
        torch.testing.assert_close(alter(s.field,entry,s.depth.new_ones(192)),s.field)

    def test_birth_and_identity(self):
        s = self.s
        old = old_edits(s,(s.rgb,s.depth,torch.ones_like(s.depth)))
        proposal = (None,None,old)
        a = torch.zeros((192,2))
        g,T = apply(s,proposal,torch.zeros(6),a)
        torch.testing.assert_close(g,s.field)
        torch.testing.assert_close(T,s.pose)
        a[:,1]=1
        g,T = apply(s,proposal,torch.zeros(6),a)
        p,i,visible = project(g[1:,:3],T,s.K)
        self.assertEqual(len(i),4800)
        self.assertTrue(torch.equal(i,s.index) and visible.all())
        self.assertTrue(torch.equal(torch.bincount(tile(i)),torch.full((192,),25)))

    def test_exact_residual_columns(self):
        s = self.s
        hit = torch.ones_like(s.depth)
        clean = (s.rgb,s.depth,hit)
        wrong = (s.rgb+.1,s.depth+.05,hit)
        G,r,b = observations(s,wrong,clean,wrong)
        torch.testing.assert_close(r,b[...,0])
        torch.testing.assert_close(torch.zeros_like(r),b[...,1])
        self.assertTrue(torch.isfinite(G).all())
        self.assertEqual(G.shape,(192,9,9))
        # A positive optical-axis displacement reduces an excess predicted depth.
        self.assertGreater(float(G[:,2,8].sum()),0.)
