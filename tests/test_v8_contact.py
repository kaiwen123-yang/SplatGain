import unittest
import torch

from splatgain.v8_contact import competition
from splatgain.v8_schur import RaySolver


class VisibilityObjective(unittest.TestCase):
    def test_conservation(self):
        gen = torch.Generator().manual_seed(11)
        one = torch.ones(2, 11, 13)
        def sample(depth):
            alpha = torch.rand(one.shape, generator=gen, requires_grad=True)
            return depth*one, torch.ones((*one.shape,3))*.2, alpha
        states = [sample(x)for x in (1.05,1.,2.)]
        weight, missing, z, c = competition(*states)
        self.assertTrue((weight>=0.).all())
        torch.testing.assert_close(weight.sum(-1)+missing,one)
        (weight.square().sum()+missing.sum()+c.square().sum()).backward()
        self.assertTrue(all(torch.isfinite(a[-1].grad).all() for a in states))

    def test_zero_jacobian_is_safe(self):
        m = RaySolver("joint",48,width=32,heads=4,layers=2,normalized=True)
        x = torch.randn(2,16,48)
        r,b = x[:,:,0],x[:,:,1]
        j = torch.zeros(2,16,6)
        y,s = m(x,r,j,b)
        q,u = m(x,r,j,b,variant="nobias")
        self.assertFalse(y.twist.any())
        torch.testing.assert_close(q.old,y.old)
        torch.testing.assert_close(s,u)
