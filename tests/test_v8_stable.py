import unittest
import torch
from splatgain.v8_stable import CheckedSolve
from splatgain.v8_bound import solve


class SelectiveSolve(unittest.TestCase):
    def test_retry_only_unbalanced(self):
        gen=torch.Generator().manual_seed(923)
        def rand(*ext):
            return torch.rand(12,64,*ext,generator=gen)
        args=[8*rand()-4,rand(6)*3-1.5,5*rand()-2.5,.5+rand(),.7+rand()*4,
              .3+rand(),rand(),1.+rand()[:,:6],.1*rand(),.8+.2*rand(),.5+rand()]
        args[1][0]=0.
        a=solve(*args,steps=1)
        check=CheckedSolve()
        b=check(*args,steps=1)
        self.assertTrue(0<check.retried<check.calls)
        self.assertEqual(check.retried,int((a.stationarity>.001).sum()))
        self.assertLess(float(b.stationarity.max()),.001)
        good=a.stationarity<=.001
        for x,y in zip(a,b,strict=True):
            self.assertTrue(torch.equal(x[good],y[good]))
        c=solve(*args,steps=18)
        torch.testing.assert_close(b.twist[~good],c.twist[~good])
        check.clear()
        self.assertEqual(check.retried+check.calls,0)

    def test_zero_force(self):
        g=torch.ones(3,8)
        check=CheckedSolve()
        r=check(g,g[...,None].expand(-1,-1,6),g,g,g,g,g,g[:,:6],0.*g,g,g,movable=False)
        self.assertEqual(0,check.retried)
        self.assertEqual(r.stationarity.sum().item(),0.)
        with self.assertRaises(ValueError):
            CheckedSolve(0.)


if __name__=="__main__":
    unittest.main()
