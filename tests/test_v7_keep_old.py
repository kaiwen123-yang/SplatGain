import unittest
import torch
from splatgain.v7_keep_old import plans,evidence,restore


class Previous(unittest.TestCase):
    def test_conservation(self):
        torch.manual_seed(177)
        x=torch.rand(2,1510,6)
        w=plans(x,1100)
        self.assertTrue((w["strict"]<=w["guard"]+1.e-6).all())
        for sl in (slice(None,1100),slice(1100,None)):
            torch.testing.assert_close(w["guard"][sl].sort().values,w["roll"][sl].sort().values)
        a=torch.rand(1100,14)
        b=torch.rand(1510,14)
        torch.testing.assert_close(restore(a,b,torch.ones(1510)),b)
        r=restore(a,b,w["appearance"])
        torch.testing.assert_close(r[:1100,7:11],a[:,7:11])
        torch.testing.assert_close(r[:,11:],b[:,11:])
        self.assertEqual(float(r[1100:,10].sum()),0.)
        self.assertRaises(ValueError,restore,a,b,w["guard"]+2.)

    def test_roles(self):
        d=torch.ones(1,2,3)
        x=torch.zeros(1,2,3,4)
        x[...,3]=1.
        y=x.clone()
        y[0,0,0,3]=1.3
        x[0,0,1,3]=1.3
        q=evidence(d,torch.zeros(1,2,3,14),x,d,y,d)
        self.assertGreater(float(q[0,0,0,0]),0.)
        self.assertGreater(float(q[0,0,1,1]),0.)
        self.assertEqual(float(q[0,0,2].sum()),0.)


if __name__=="__main__":
    unittest.main()
