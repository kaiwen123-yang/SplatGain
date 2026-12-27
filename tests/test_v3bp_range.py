import unittest
import numpy as np
from splatgain.v3bp_range import Loss,minimise,proposal,transform,local,sample


class RangeCheck(unittest.TestCase):
    def test_grid(self):
        rng=np.random.default_rng(49)
        n=800
        a=Loss(np.exp(rng.normal(size=n)),rng.normal(size=n),None)
        b=Loss(np.exp(rng.normal(size=n)),rng.normal(size=n),None)
        limit=rng.uniform(0.,2.,n)
        ans=minimise(a,b,limit)
        cost=np.maximum(a.change(ans),b.change(ans))
        self.assertLessEqual(cost.max(),1.e-11)
        self.assertTrue((np.abs(ans)<=limit).all())
        for k in np.linspace(-1.,1.,1001):
            self.assertTrue((cost<=np.maximum(a.change(k*limit),b.change(k*limit))+1.e-10).all())

    def test_veto_and_intersection(self):
        a=Loss(np.array([1.,1.,1.]),np.array([1.,-2.,0.]),None)
        b=Loss(np.array([1.,5.,1.]),np.array([-1.,-4.,1.]),None)
        opt=minimise(a,b,np.full(3,3.))
        np.testing.assert_allclose(opt,[0.,1.,0.])
        with self.assertRaises(ValueError):
            minimise(a,b,np.full(3,-1.))

    def test_image_invariance(self):
        rng=np.random.default_rng(417)
        n=256
        x=rng.normal(size=(n,3))
        x[:,2]=rng.uniform(.4,6.,n)
        origin=rng.normal(size=(n,3))
        log=rng.uniform(-5.,-2.,(n,3))
        scale=rng.uniform(-.06,.06,n)
        y,updated=transform(x+origin,log,origin,scale)
        after=y-origin
        np.testing.assert_allclose(x[:,:2]/x[:,2:],after[:,:2]/after[:,2:],atol=1.e-12)
        def project(p,l):
            J=np.zeros((n,2,3));J[:,:,:2]=np.eye(2)
            J[:,:,-1]=-p[:,:2]/p[:,2:]
            J/=p[:,2:,None]
            B=J*np.exp(l[:,None])
            return B@B.transpose(0,2,1)
        np.testing.assert_allclose(project(x,log),project(after,updated),atol=1.e-12)
        with self.assertRaises(ValueError):
            transform(x,log,origin,np.full(n,-1.))

    def test_measured_views(self):
        T=np.tile(np.eye(4),(6,1,1))
        K=np.array([[30.,0.,15.],[0.,30.,11.],[0.,0.,1.]])
        P=np.array([[.0,0.,1.02]])
        z=np.ones((6,24,32))
        a,k=proposal(P,T[0],T,K,z,3)
        self.assertLess(a["checked"][0],0.)
        self.assertEqual(k["retained"],1)
        z[3:]=1.04
        b,k=proposal(P,T[0],T,K,z,3)
        self.assertEqual(b["minimax"][0],0.)
        z[3:]=0.
        u,k=proposal(P,T[0],T,K,z,3)
        self.assertEqual(k["available"],0)
        self.assertEqual(u["checked"][0],0.)

    def test_occluding_edges(self):
        c=np.array([[0.,0.,1.05]])
        K=np.array([[80.,0.,8.],[0.,80.,6.],[0.,0.,1.]])
        z=np.ones((12,16))
        z[6,9]=1.6
        self.assertFalse(sample(c,K,z)[0][0])


if __name__=="__main__":
    unittest.main()
