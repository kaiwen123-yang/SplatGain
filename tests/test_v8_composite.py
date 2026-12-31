"""Small CPU checks for closed-form optical controls."""
import unittest
import torch
from splatgain.v8_composite import colours


class ColourTest(unittest.TestCase):
    def test_foregrounds(self):
        a=torch.tensor([0.,.4,.9,1.,1.])
        b=torch.tensor([0.,1.,0.,.5,1.])
        c0=torch.tensor([.7,.6,.5])
        c1=torch.tensor([.4,.3,.2])
        def layer(m,c):
            z=(m>=.5).float()*2
            return z,.05*(1.-m[:,None])+c*m[:,None],m
        old=layer(a,c0)
        new=layer(b,c1)
        y=dict(colours(old,new))
        self.assertEqual(len(y),8)
        for q in y.values():
            self.assertTrue(torch.isfinite(q).all())
            self.assertTrue(((q>=0.)&(q<=1.)).all())
            torch.testing.assert_close(q[0],torch.full_like(c0,.05))
        torch.testing.assert_close(y["union"][-1],(c0+c1)/2)
        torch.testing.assert_close(y["mass"][-1],y["mix"][-1])
        torch.testing.assert_close(y["missing"][1],c1)
        torch.testing.assert_close(y["missing"][2:],y["mix"][2:])
        torch.testing.assert_close(y["new"][3],c1)
        torch.testing.assert_close(y["over"][2],old[1][2])
        torch.testing.assert_close(y["over"][-1],c0)
        torch.testing.assert_close(y["conditional"][2],c0)

    def test_opaque_threshold(self):
        a=torch.ones((3,))
        z=torch.tensor([0.,1.,1.])
        b=torch.tensor([.499,.5,.501])
        x=torch.full((3,3),.7)
        y=.05*(1-b[:,None])+torch.full_like(x,.4)*b[:,None]
        modes=dict(colours((a,x,a),(z,y,b)))
        torch.testing.assert_close(modes["mix"][0],x[0])
        torch.testing.assert_close(modes["mix"][1:],.65*x[1:]+.35*torch.full_like(x[1:],.4))
