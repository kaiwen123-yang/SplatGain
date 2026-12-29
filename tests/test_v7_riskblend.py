"""Envelope inequalities and gradients are checked without any reference scene."""
import unittest
import torch
import numpy as np
from splatgain.v7_riskblend import scale_peak,coordinate_map,commit,solve,predict
from splatgain.v5_wire import decode


class Risk(unittest.TestCase):
    def test_envelope(self):
        p=torch.linspace(.001,.999,101,dtype=torch.float64)[:,None,None]
        k=torch.linspace(0.,1.,35,dtype=torch.float64)[None,:,None]
        w=torch.linspace(0.,1.,43,dtype=torch.float64)[None,None,:]
        tau=lambda a:-torch.log1p(-a*k)
        middle=w*tau(p)
        self.assertTrue((tau(scale_peak(p,w,"linear"))<=middle+1.e-11).all())
        self.assertTrue((tau(scale_peak(p,w,"thick"))>=middle-1.e-11).all())

    def test_endpoints(self):
        g=torch.zeros(5,14)
        g[:,0]=torch.arange(5)
        g[:,2]=1.
        g[:,3]=1.
        g[:,7:10]=.05
        g[:,10]=.4
        h=g.clone()
        h[:,10]=.75
        code,mix=coordinate_map(g,h)
        for k in ("linear","thick","binary"):
            for flag in (0,1):
                result=decode(commit(code,mix,g.new_full((5,),float(flag)),k))
                self.assertTrue(np.array_equal(result[5*flag:5*flag+5,10],mix[5*flag:5*flag+5,10].numpy()))
                self.assertEqual(np.count_nonzero(result[5*(1-flag):5*(1-flag)+5,10]),0)

    def test_conditional(self):
        a=torch.tensor([[3.,3.,4.],[1.,1.,3.]])
        b=torch.tensor([[.02,.02,2.],[3.,3.,3.]])
        flag=torch.tensor([True,False])
        problem=dict(row=torch.arange(2),col=torch.arange(2),v=b-a,a=a,b=b,atoms=2,
                     strict=flag,seen=~flag,ok=~flag,rear=flag|~flag,valid=flag|~flag,kept=flag|~flag,
                     p=torch.tensor([.9,.1]))
        x,c,first,last=solve(problem,"strict")
        self.assertEqual(c,1)
        self.assertLess(last,.01*first)
        self.assertTrue(torch.all(x>.85))
        torch.testing.assert_close(predict(problem,x*0.),a)
        torch.testing.assert_close(predict(problem,x*0.+1.),b)


if __name__=="__main__":
    unittest.main()
