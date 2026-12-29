"""Check the insertion interval against explicit front-to-back compositing."""
import unittest
import torch
from splatgain.v7_deposit import feasible,radius,widths,combine_evidence,proposed


class Insertion(unittest.TestCase):
    def test_dense_compositor(self):
        gen=torch.Generator().manual_seed(11013)
        base=torch.rand(5,4096,dtype=torch.double,generator=gen)
        tau=base[0]*5.
        z=base[1]*4.+.35
        F=z-.34*base[2]
        B=base[3]
        R=z+.65*base[4]
        lo,hi,ok=feasible(tau,F,B,R,z)
        self.assertGreater(int(ok.sum()),100)
        self.assertGreater(int((~ok).sum()),100)
        def actual(a):
            # Explicit product with the middle deposit; no interval formula.
            p=1.-(-tau).exp()
            mass=p+(1.-p)*a+(1.-p)*(1.-a)*B
            depth=(p*F+(1.-p)*a*z+(1.-p)*(1.-a)*B*R)/mass.clamp_min(1.e-12)
            return ((depth-z).abs()<=.055+1.e-12)&(mass>=.78-1.e-12)
        self.assertTrue(actual(lo)[ok].all()and actual(hi)[ok].all())
        for v in torch.linspace(0.,.995,401,dtype=torch.double):
            expected=ok&(v>=lo)&(v<=hi)
            self.assertTrue(torch.equal(expected,actual(v)))

    def test_empty_and_opaque(self):
        z=torch.tensor([1.,1.,1.,1.],dtype=torch.double)
        tau=torch.tensor([0.,30.,0.,.10],dtype=torch.double)
        F=z-.35
        B=torch.tensor([0.,.1,.99,.95],dtype=torch.double)
        lo,hi,ok=feasible(tau,F,B,z+.6,z)
        self.assertAlmostEqual(float(lo[0]),.78)
        self.assertFalse(ok[1])
        self.assertTrue(ok[2]and lo[2]>.8)
        self.assertTrue((hi[ok]>=lo[ok]).all())
        self.assertRaises(ValueError,feasible,tau,F,B,z+.6,z,target=.2)

    def test_displaced_tail(self):
        peak=torch.tensor([.80,.96,.65])
        distance=torch.tensor([1.,2.,3.])
        width=radius(distance,peak,1.08)
        self.assertTrue((peak*torch.exp(-.5*distance.square()/(width.square()+.09))<.02501).all())
        z=torch.ones(1,8,9)
        z[0,3,2]=2.
        z[0,0,1]=2.
        pts=torch.tensor([[0,3,3],[0,0,0],[0,7,8]])
        w,legal,overlap=widths(z,z>1.,pts,peak,(500.,500.,4.,3.5))
        self.assertTrue(legal.all())
        self.assertTrue((w[:2,0]<w[:2,1]).all())
        self.assertEqual(overlap.tolist(),[True,True,False])
        self.assertAlmostEqual(float(w[2,0]),1.08,places=4)

    def test_ambiguous_and_empty(self):
        d=torch.ones(1,1,4)
        obs=torch.zeros(*d.shape,14)
        obs[...,0]=1.;obs[...,1]=2.;obs[...,2:4]=3.
        obs[...,1:,9]=1.
        obs[...,10]=torch.tensor([.1,.15,.8,.5])
        z,*_=combine_evidence(obs,d)
        self.assertEqual(z.tolist(),[[[1.,1.,2.,0.]]])
        flags={k:torch.empty(0,dtype=torch.bool)for k in ("accepted","valid","extra","front")}
        pool=dict(g=torch.empty(0,14),edge=torch.empty(0),quality=torch.empty(0),flags=flags)
        self.assertEqual(proposed(pool,"joint").shape,(0,14))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
