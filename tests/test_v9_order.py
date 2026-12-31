"""Finite support checks for range ordering and a two-view consistency veto."""
import unittest
import torch
from splatgain.v9_order import reference,estimates,adjust


class OrderChecks(unittest.TestCase):
    def test_two_coincident_rays(self):
        d=.03
        a=.9
        opacity=torch.full((1,2),a,dtype=torch.double)
        z=torch.tensor([[1.-d,1.+d]],dtype=torch.double)
        first,flat,last=reference(opacity,z)[0]
        self.assertAlmostEqual(float(first),1.-a*d/(2.-a),places=13)
        self.assertAlmostEqual(float(flat),1.,places=13)
        self.assertAlmostEqual(float(last),1.+a*d/(2.-a),places=13)

    def test_inequality(self):
        torch.manual_seed(33)
        z=torch.rand(107,43,dtype=torch.double).sort(dim=1).values
        x=reference(torch.rand_like(z),z)
        self.assertTrue((x[:,:2]<=x[:,1:]).all())
        with self.assertRaises(ValueError):
            reference(torch.ones_like(z),z.flip(-1))

    def test_shared_correction(self):
        x=torch.tensor([[[4.,.15,.14,.01,.01],[4.,.13,.10,.01,.012]],
                        [[4.,.15,.14,.01,.01],[4.,-.13,-.10,.01,.012]],
                        [[4.,.15,.14,.01,.01],[0.,0.,0.,0.,0.]]])
        q=estimates(x)
        self.assertGreater(q["both"][0],.01)
        self.assertTrue((q["both"][1:]==0.).all())
        self.assertTrue(torch.equal(q["reverse"],-q["order"]))
        g=torch.zeros((3,14))
        g[:,3]=1.
        v=adjust(g,q["order"]*30.)
        self.assertTrue(torch.equal(g[:,3:],v[:,3:]))
        self.assertLessEqual(float(v[:,:3].abs().max()),.040001)


if __name__=="__main__":
    unittest.main()
