import unittest
import torch
from splatgain.v3y_read import first, lookup, consensus


class TestRead(unittest.TestCase):
    def test_hold_selection(self):
        a = torch.tensor([[.501,.20,0.],[.9,.50,.01]])
        b = torch.tensor([[.499,.52,0.],[.90,0.,0.]])
        z = torch.tensor([[1.,3.,5.],[4.,6.,7.]])
        torch.testing.assert_close(lookup(z,b,first(a)),torch.tensor([1.,0.,0.]))
        torch.testing.assert_close(lookup(z,b,first(b)),torch.tensor([4.,3.,0.]))
        with self.assertRaises(ValueError):
            first(a,0.)

    def test_robust_fallback(self):
        z = torch.tensor([[1.,1.,1.],[1.2,2.,1.],[6.,4.,1.]])
        a = torch.tensor([[.7,.8,.1],[.8,.1,.1],[.9,.05,.1]])
        result = consensus(z,a,torch.zeros(3),torch.tensor([3.,3.,3.]))
        torch.testing.assert_close(result,torch.tensor([1.2,1.,3.]))
        for j in range(2):
            old = (a*(z-result[None]).abs()).sum(0)[j]
            self.assertTrue(all(old<=(a[:,j]*(z[:,j]-s).abs()).sum()+1.e-5 for s in z[:,j]))
