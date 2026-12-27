import unittest
import torch
from splatgain.v3br_relative import Contact,change,current,alternatives,DELTA


class Relative(unittest.TestCase):
    def setUp(self):
        gen=torch.Generator().manual_seed(210)
        def draw(*shape):
            return torch.randn(*shape,generator=gen,dtype=torch.float64)
        anchor=draw(30)
        anchor[:6]=0.
        self.c=Contact(draw(80,24)*.27,draw(80),draw(80).sigmoid(),anchor).check()
        self.u=draw(40,2).sigmoid()
        self.u[:,1]-=.25

    def test_original_and_rebased(self):
        a,b,x,y=change(self.c,self.u)
        torch.testing.assert_close(b-a,x,atol=1.e-13,rtol=1.e-12)
        self.assertGreater((y-x).abs().max(),1.e-6)
        self.assertTrue(torch.equal(y[:6],torch.zeros_like(y[:6])))

    def test_direct_gradient(self):
        c,u=self.c,self.u
        a,b,x,y=change(c,u)
        before=torch.zeros_like(u)
        before[:,1]=-.25
        def gradient(v,seed):
            G=c.direction
            return v+G.T@(current(c,u)*(seed+G@v)-current(c,before)*seed)
        g=gradient(y[6:]/DELTA,c.error)
        h=gradient(x[6:]/DELTA,c.error+c.direction@(a[6:]/DELTA))
        self.assertLess(max(g.abs().max(),h.abs().max()),2.e-12)

    def test_no_change(self):
        u=torch.zeros_like(self.u)
        u[:,1]=-.25
        actions=alternatives(self.c,u)
        self.assertTrue(torch.equal(actions["joint"],actions["common"]))
        for k in ("relative","centered","half","double","reverse"):
            torch.testing.assert_close(actions[k],self.c.anchor,rtol=0.,atol=0.)

    def test_difference_direction(self):
        c=self.c
        t=self.u.clone().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda a:change(c,a)[2:],(t,),fast_mode=True))


if __name__=="__main__":
    unittest.main()
