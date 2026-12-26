import unittest

import torch
from splatgain.v3w_dense import pack, packet, solve_packet, points, tiles, raster
from splatgain.v3w_solve import RaySolver


def fixture():
    d = torch.ones(5,120,160)*1.5
    c = torch.full((5,120,160,3),.4)
    T = torch.eye(4).repeat(5,1,1)
    K = torch.tensor([[131.25,0.,79.625],[0.,131.25,59.625],[0.,0.,1.]])
    return d,c,T,K


class TestPhysical(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_layout(self):
        q = torch.randn(2,19200,4)
        torch.testing.assert_close(raster(tiles(q)),q)

    def test_static(self):
        root = pack(*fixture())
        p = packet(root,torch.tensor([0,1,4]))
        q = points(p,solve_packet(p))
        self.assertFalse(q["share"][0].any())
        self.assertTrue(q["share"][1].any())
        self.assertEqual(q["twist"].abs().max(),0)
        torch.testing.assert_close(q["center"],p["q"],rtol=0.,atol=1.e-7)
        self.assertTrue(torch.all(q["ids"][1][q["share"][1]>0] < 19200))

    def test_no_future_or_false_link(self):
        d,c,T,K = fixture()
        d[0] = .9
        p = packet(pack(d,c,T,K),torch.tensor([1]))
        self.assertFalse(p["prior"].any())
        d[2:] += .14
        T[3:,0,3] = .2
        other = packet(pack(d,c,T,K),torch.tensor([1]))
        torch.testing.assert_close(p["x"],other["x"],atol=0.,rtol=0.)

    def test_shared_gradient(self):
        torch.manual_seed(61)
        d,c,T,K = fixture()
        d[1] += .02
        n = RaySolver(width=48,heads=4)
        p = packet(pack(d,c,T,K),torch.tensor([1]))
        y = solve_packet(p,n)
        self.assertLess(float(y["incoming"].mean().detach()),0)
        out = points(p,y)
        (out["center"].mean()+out["alpha"].mean()).backward()
        self.assertTrue(all(x.grad is None or x.grad.isfinite().all() for x in n.parameters()))
        self.assertGreater(float(n.pose[0].weight.grad.abs().sum()),0.)
        self.assertGreater(float(n.message.weight.grad.abs().sum()),0.)
        self.assertGreater(float(n.layers[0].qkv.weight.grad.abs().sum()),0.)
