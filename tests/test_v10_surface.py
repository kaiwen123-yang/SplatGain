import unittest
import torch

from splatgain.v10_surface import split_mask, exposure_fit, signed_update, transfer
from experiments.v10_protocol import acceptance


class Evidence(unittest.TestCase):
    def test_balanced(self):
        for v in (torch.arange(33)%2,torch.arange(35)//19):
            a,b=split_mask(v)
            self.assertFalse((a&b).any())
            self.assertTrue((a|b).all())
            for k in (0,1):
                self.assertEqual(int((v[b]==k).sum()),int((v==k).sum())//5)

    def test_both_quadratics(self):
        torch.manual_seed(1)
        a=torch.randn(256,2,5)
        a[:,:,0]=torch.rand(256,2)*10
        y=signed_update(a)
        self.assertGreater(int((y!=0).sum()),20)
        margin=2*y[:,None]*a[:,:,2]-y[:,None].square()*(a[:,:,0]+2.)
        self.assertTrue((margin>=0.).all())
        self.assertTrue((y.abs()<=.04).all())

    def test_mask(self):
        c=torch.full((2,10,10,3),100,dtype=torch.uint8)
        d=torch.ones(2,10,10)
        estimate=d.clone()
        estimate[1]=2.
        bias,valid=exposure_fit(c.float()/255.+.05,c,estimate,d)
        self.assertTrue((bias[0]>0).all())
        self.assertFalse(valid[1].any() or bias[1].any())

    def test_two_centres(self):
        g=torch.tensor([[0.,0.,1.,1.,0.,0.,0.,.02,.01,.001,.6,.1,.2,.3]])
        votes=torch.zeros(1,2,9,3)
        votes[:,:,6:,1:]=3
        self.assertTrue(torch.equal(transfer(g,votes,"protected"),g))
        votes[:,:,4,0]=4
        y=transfer(g,votes,"protected")
        self.assertLess(float(y[0,7]*y[0,8]),float(g[0,7]*g[0,8]))
        self.assertAlmostEqual(float((y[:,7:9].prod(1)*y[:,10]).sum()),.00012,places=7)

    def test_gate(self):
        data=[dict(window=f"fit{i}_{j:02d}",feasible=True,missed=i==1)
              for i in range(3)for j in range(20)]
        self.assertFalse(acceptance(data)[0])
        data[0]["missed"]=True
        self.assertTrue(acceptance(data)[0])
