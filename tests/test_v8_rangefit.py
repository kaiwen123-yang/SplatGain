import math
import unittest
import torch
from splatgain.v8_rangefit import normal_band,Geometry,orient,distribution
from splatgain.v8_optics import SurfaceEdits,risk


class RangeUpdate(unittest.TestCase):
    def test_probability_integral(self):
        x=torch.tensor([0.,.1,.2,-.2],dtype=torch.double)
        p=normal_band(x,torch.full_like(x,.05),.10)
        self.assertAlmostEqual(p[0].item(),math.erf(2/math.sqrt(2)),places=12)
        self.assertAlmostEqual(p[2].item(),p[3].item(),places=12)
        self.assertTrue(p[0]>p[1]>p[2]>0.)

    def test_rotation_composition(self):
        q=torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.]],dtype=torch.double)
        delta=torch.tensor([[0.,0.,1.],[0.,0.,1.]],dtype=q.dtype,requires_grad=True)
        h=orient(q,delta)
        torch.testing.assert_close(h.norm(dim=1),torch.ones(2,dtype=q.dtype))
        self.assertAlmostEqual((h[1,2]/h[1,1]).item(),.14)
        self.assertTrue(torch.autograd.gradcheck(lambda d:orient(q,d),delta))

    def test_base_and_range(self):
        g=torch.ones(2,14)
        g[:,4:7]=0.
        v=torch.tensor([[0.,0.,1.,1.],[0.,0.,1.,7.]])
        a,b,c=SurfaceEdits(g),Geometry(g,v,"base"),Geometry(g,v,"range")
        with torch.no_grad():
            a.change.fill_(.3)
            b.change[:,:10]=a.change
            c.change[:,:10]=a.change
        torch.testing.assert_close(a(),b())
        torch.testing.assert_close(b()[0],c()[0])
        self.assertGreater(c()[1,2],b()[1,2])
        torch.testing.assert_close(c()[1,:2],b()[1,:2])

    def test_photo_gradient_unchanged(self):
        t=torch.ones(1,2,3,dtype=torch.double)
        rgb=t[...,None].expand(-1,-1,-1,3)
        c0=torch.full_like(rgb,.3,requires_grad=True)
        c1=torch.full_like(rgb,.8,requires_grad=True)
        a,b=(t*.9,c0,.6*t),(t*1.05,c1,.7*t)
        ref=torch.autograd.grad(risk(a,b,t,rgb,"marginal")[0],(c0,c1))
        change=torch.autograd.grad(distribution(a,b,t,rgb,True)[0],(c0,c1))
        for x,y in zip(ref,change,strict=True):
            torch.testing.assert_close(x,y)


if __name__=="__main__":
    unittest.main()
