import unittest
import torch
from splatgain.v3y_influence import excluded, Influence
from splatgain.v3w_dense import pack,packet


class TestInfluence(unittest.TestCase):
    def test_against_explicit_deletion(self):
        torch.manual_seed(11)
        J = torch.randn(3,24,6,dtype=torch.double)
        w = torch.rand(3,24,dtype=torch.double)
        z = torch.randn(3,24,dtype=torch.double)
        diag = torch.rand(3,6,dtype=torch.double)+.1
        low = excluded(J,w,z,diag,4)
        for k in range(6):
            q = w.clone()
            q[:,4*k:4*(k+1)] = 0.
            H = J.transpose(1,2)*q[:,None]
            right = torch.linalg.solve(H@J+torch.diag_embed(diag),H@z.unsqueeze(-1))
            torch.testing.assert_close(low[:,k],right[:,:,0],rtol=1.e-10,atol=1.e-10)
        with self.assertRaises(ValueError):
            excluded(J,w,z,diag,5)

    def test_gradient_and_zero(self):
        torch.manual_seed(12)
        J = torch.randn(1,8,6,dtype=torch.double)
        w = torch.rand(1,8,dtype=torch.double,requires_grad=True)
        z = torch.randn(1,8,dtype=torch.double,requires_grad=True)
        diag = torch.ones(1,6,dtype=torch.double)
        self.assertTrue(torch.autograd.gradcheck(lambda x,y: excluded(J,x,y,diag,2),(w,z)))
        self.assertEqual(int(excluded(J,w*0,z,diag,2).count_nonzero()),0)

    def test_sensor_message(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        d = torch.ones(4,120,160)*1.7
        d[1,:,:90] += .021
        c = torch.full((4,120,160,3),.4)
        T = torch.eye(4).repeat(4,1,1)
        K = torch.tensor([[131.25,0.,79.625],[0.,131.25,59.625],[0.,0.,1.]])
        p = packet(pack(d,c,T,K),torch.tensor([1]))
        x = torch.zeros(1,19200,3)
        n = Influence("attention",48,4)
        a = n(p,x)
        b = n(p,x,intervene="blind")
        self.assertGreater(float((a["channels"]-b["channels"]).abs().max().detach()),0.)
        a["incoming"].square().mean().backward()
        self.assertTrue(all(v.grad is None or torch.isfinite(v.grad).all() for v in n.parameters()))
        self.assertGreater(float(n.routed[0].weight.grad.abs().sum()),0.)
        m = Influence("external",48,4)
        with torch.no_grad():
            torch.testing.assert_close(m(p,x)["channels"],m(p,x,intervene="blind")["channels"])
