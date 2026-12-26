"""Checks for the lattice, zero treatment, masking and matched initializations."""
import unittest
import torch
from splatgain.v3v_value import Marginal, ARMS, inclusion, mobius, objective, targets, choose


def inputs():
    n,t = 2,7
    u = torch.zeros(n,8,t,24)
    u[:,:,:,12:18]=torch.randn(n,8,1,6)
    for i in range(8):
        for j in range(3):
            if i&(1<<j):
                u[:,i,j,3] = 1.
                u[:,i,j,9] = 1.
    valid = torch.ones(n,t,dtype=torch.bool)
    valid[:,-1] = False
    eligible = torch.ones(n,8,dtype=torch.bool)
    eligible[1,4:] = False
    return dict(x=torch.randn(n,t,344),valid=valid,action=u,cue=torch.randn(n,t,24),
                edges=torch.randn(n,3,t,t),overlap=torch.eye(t).expand(n,t,t),impact=torch.randn(n,t,12),
                cam=torch.randn(n,13),eligible=eligible)


class TestValues(unittest.TestCase):
    def test_inverse(self):
        Z = inclusion("vjoint")
        eye = torch.eye(8)
        eye[0,0] = 0
        torch.testing.assert_close(mobius()@Z,eye)
        torch.testing.assert_close(Z@mobius(),eye)
        self.assertEqual(inclusion("vadd")[7].sum().item(),3)

    def test_rates(self):
        y = torch.zeros(1,8,4,2,5)
        y[...,3] = torch.tensor([20.,80.])
        y[0,2,:,0,0] = 2.
        y[0,2,:,1,1] = 1.
        t = targets(y)
        self.assertEqual(int(t[0,0].count_nonzero()),0)
        self.assertAlmostEqual(float(torch.sinh(t[0,2,0,1])*.04),1.,places=5)
        self.assertAlmostEqual(float(torch.sinh(t[0,2,0,2])*.15),10.,places=5)
        self.assertAlmostEqual(float(torch.sinh(t[0,2,0,3])*.08),1.25,places=5)
        legal = torch.ones(1,8,dtype=torch.bool)
        self.assertEqual(choose(t,legal,"vjoint")[1].item(),2)
        legal[:,2] = False
        self.assertEqual(choose(t,legal,"vjoint")[1].item(),0)

    def test_capacity_and_gradient(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        b = inputs()
        y = torch.zeros(2,8,4,2,5)
        y[...,3] = 100.
        y[:,1:3,:,:,0] = 1
        before = None
        for arm in ARMS:
            torch.manual_seed(11)
            net = Marginal(arm,48,4)
            weights = torch.cat([p.detach().flatten() for p in net.parameters()])
            if before is None:
                before = weights
            torch.testing.assert_close(weights,before,rtol=0,atol=0)
            out = net(b)
            self.assertEqual(out[0].shape,(2,8,4,5))
            self.assertEqual(int(torch.count_nonzero(out[0][:,0])),0)
            loss = objective(net,out,y,b["eligible"])
            loss.backward()
            self.assertTrue(loss.isfinite())
            self.assertTrue(any(float(p.grad.norm())>0 for p in net.blocks[0].parameters() if p.grad is not None))
            self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in net.parameters()))

    def test_illegal_options(self):
        torch.manual_seed(6)
        model = Marginal("vjoint",48,4).eval()
        b = inputs()
        old = model(b)[0]
        b["action"][1,4:] += 300.
        new = model(b)[0]
        torch.testing.assert_close(old[1,:4],new[1,:4],rtol=0,atol=0)
