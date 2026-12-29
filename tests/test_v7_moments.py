import unittest
import torch
from splatgain.v7_moments import moments,equivalent,change,duplicate,collapse


class Moments(unittest.TestCase):
    def test_integrals(self):
        p=torch.tensor([0.,.0039,.35,.85,.999,1.],dtype=torch.float64)
        x=torch.linspace(0.,30.,50001,dtype=p.dtype)[:,None]
        for m in (1,2,4):
            child,i0,i1=moments(p,m)
            absorption=1.-(1.-child*torch.exp(-x))**m
            torch.testing.assert_close(absorption[0],p,atol=1.e-12,rtol=1.e-12)
            torch.testing.assert_close(torch.trapezoid(absorption,x,dim=0),i0,atol=2.e-7,rtol=1.e-7)
            torch.testing.assert_close(torch.trapezoid(x*absorption,x,dim=0),i1,atol=2.e-7,rtol=1.e-7)
            for name in ("area","two"):
                alpha,sigma=equivalent(p,m,name)
                torch.testing.assert_close(alpha*sigma.square(),i0)
                self.assertTrue((alpha<=1.).all()and (sigma>0.).all())
                if name=="two":
                    use=alpha<1.
                    torch.testing.assert_close((alpha*sigma**4)[use],i1[use])

    def test_inactive_and_compression(self):
        g=torch.rand(100,14)
        g[:,3:7]=g.new_tensor([1.,0.,0.,0.])
        g[:,7:10]+=.01
        gate=torch.arange(len(g))%2==0
        q=duplicate(g,gate.float())
        self.assertTrue(torch.equal(q[0::2][~gate],g[~gate]))
        self.assertEqual(q[1::2][~gate,10].sum().item(),0.)
        r=collapse(g,g,~gate)
        torch.testing.assert_close(r,change(g,gate.float(),2,"area"))
        self.assertTrue(torch.equal(r[~gate],g[~gate]))
        shifted=g.clone()
        shifted[:,1]+=.2
        merged=collapse(g,shifted,~gate)
        torch.testing.assert_close(merged[gate,1],g[gate,1]+.1)
        torch.testing.assert_close(merged[gate,8].square(),r[gate,8].square()+.01)

    def test_bad_weights(self):
        with self.assertRaises(ValueError):
            moments(torch.tensor([-1.]),2)
        with self.assertRaises(ValueError):
            moments(torch.tensor([.4]),0)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
