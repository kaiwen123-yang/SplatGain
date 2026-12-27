import unittest
from dataclasses import replace
from math import log
import numpy as np
from splatgain.v3bu_radius import FLOOR,thickness,threshold,covariance,below
from splatgain.v3bu_fragments import Sites,foreground,choose,observe,inject
from splatgain.v3bu_guard import incidence,measure,repair
from splatgain.v3x_compact import pack,unpack


class NativeRadius(unittest.TestCase):
    def test_independent_binary_search(self):
        rng=np.random.default_rng(711)
        N=8192
        J=rng.normal(size=(N,2,3))
        C=J@J.transpose(0,2,1)
        M=C[:,(0,0,1),(0,1,1)]
        v=2.*rng.normal(size=(N,2))
        peak=rng.uniform(.01,1.,N)
        allowed=rng.uniform(.001,.22,N)
        def absorption(s):
            A=s[:,None,None]*C+FLOOR*np.eye(2)
            y=np.linalg.solve(A,v[:,:,None])[:,:,0]
            return peak*np.exp(-.5*(y*v).sum(1))
        solution=threshold(M,v,peak,allowed)
        lo,hi=np.zeros(N),np.ones(N)
        failed=absorption(lo)>allowed
        for _ in range(40):
            mid=(lo+hi)/2.
            good=absorption(mid)<=allowed
            lo=np.where(good,mid,lo)
            hi=np.where(good,hi,mid)
        lo[failed]=-1.
        np.testing.assert_allclose(solution,lo,atol=2.e-10,rtol=1.e-9)
        self.assertTrue((absorption(solution.clip(0.,1.))[~failed]<=allowed[~failed]+1.e-10).all())

    def test_exact_center(self):
        m=np.array([[2.,0.,1.],[2.,0.,1.]])
        result=threshold(m,np.zeros((2,2)),np.array([.90,.01]),np.array([.02,.02]))
        np.testing.assert_equal(result,[-1.,1.])
        x=np.linspace(.00003,1.,2048)
        assert (below(x).astype("d")<=x).all()
        with self.assertRaises(ValueError):
            threshold(m*0.,np.zeros((2,2)),np.ones(2),np.full(2,.02))

    def test_measured_visibility(self):
        z=np.full((4,480,640),2.)
        z[:,150:230,220:222]=1.2
        T=np.tile(np.eye(4),(len(z),1,1))
        K=np.array([[525.,0.,319.5],[0.,525.,239.5],[0.,0.,1.]])
        q=observe(z,K,T)
        self.assertTrue((q.votes==3).all())
        items,used,distinct=choose(q,100)
        self.assertGreater(used,distinct)
        self.assertEqual(len(items),distinct)
        z[:,150:230,222:238]=0.
        z[:,145:240,200:220]=0.
        self.assertEqual(len(observe(z,K,T)),0)

    def test_quantized_repair(self):
        T=np.tile(np.eye(4),(4,1,1))
        K=np.array([[525.,0.,319.5],[0.,525.,239.5],[0.,0.,1.]])
        xyz=np.array([[.5/525.,.5/525.,1.]])
        sites=Sites(np.zeros(1,"i8"),np.array([[320,240]]),xyz,np.array([[4,0]]),np.full((1,2),2.),
                    np.array([1./525.]),np.array([3]),np.array([0]),np.array([4]))
        g=np.zeros((15,14),"f")
        g[:,3]=1.
        g[:,7:10]=[.016,.016,.0032]
        g[:,10:]=.8
        g[:,:3]=xyz
        g[0,:3]=[-.2,-.2,.8];g[1,:3]=[.2,.2,1.5]
        g[-1,10]=0.
        g[-1,2]=-.7  # Inactive slot can be behind the lens in the unmodified control.
        orig=pack(g)
        mask=np.array([14])
        x=inject(orig,sites,mask,T,np.zeros((4,480,640,3),"u1"),1.3)
        ready=unpack(x)
        p,z,M=covariance(ready[mask],np.zeros(1,int),T,K)
        self.assertLess(abs(p-sites.xy).max(),.01)
        d=incidence(ready,sites,T,K)
        self.assertEqual(measure(ready,d,T,K)["over"],2)
        out,record=repair(orig,x,mask,d,T,K,"complete")
        self.assertEqual(record["over"],0)
        self.assertEqual(len(orig),len(out))
        self.assertEqual(repair(orig,x,mask,d,T,K,"prior")[0],orig)
        self.assertEqual(repair(orig,x,mask,d,T,K,"add")[0],x)
        self.assertGreater(unpack(out)[-1,10],.9)
        with self.assertRaises(ValueError):
            inject(orig,sites,np.array([0]),T,np.zeros((4,480,640,3),"u1"),1.)

    def test_no_target(self):
        z=np.full((480,640),1.)
        self.assertEqual(len(foreground(z)[0]),0)
        z[240,310]=.5
        self.assertEqual(len(foreground(z)[0]),0)


if __name__=="__main__":
    unittest.main()
