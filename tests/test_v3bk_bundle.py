"""Numerical checks on complete RGB-D track elimination."""
import unittest
import numpy as np
from splatgain.v3bk_bundle import (Observations,changed,linear,fit,normal,prior_matrix,solve_step,CAL_STD)


def make():
    rng=np.random.default_rng(352)
    n=5
    T=np.tile(np.eye(4),(n,1,1))
    T[:,:3,3]=rng.normal(0,.12,(n,3))
    X=rng.uniform([-1.,-.6,1.1],[1.,.6,3.],(35,3))
    groups=[np.sort(rng.choice(n,int(rng.integers(2,n+1)),replace=False)) for _ in X]
    begin=np.r_[0,np.cumsum(list(map(len,groups)))]
    e=np.concatenate(groups)
    p=np.repeat(X,np.diff(begin),axis=0)-T[e,:3,3]
    u=p[:,:2]/p[:,2:]*525.+[319.5,239.5]
    data=Observations.from_groups(n,e,begin,p,u)
    q=rng.normal(0,.01,(n,6))
    q[0]=0.
    return data,changed(T,q),X,T


class BundleTest(unittest.TestCase):
    def test_reject_duplicate_frame(self):
        x,T,X,_=make()
        a=x.frame.copy()
        a[1]=a[0]
        with self.assertRaises(ValueError):
            Observations.from_groups(x.n,a,x.begin,x.xyz,x.uv)

    def test_forward_difference(self):
        data,T,X,_=make()
        rng=np.random.default_rng(42)
        dx=rng.normal(0,.2,(len(T),6))
        dl=rng.normal(0,.15,X.shape)
        dc=rng.normal(0,.5,6)
        for kind in ("metric","pinhole","intrinsic"):
            c=np.array([1.,-3.,1.,2.,.07,-.03]) if kind=="intrinsic" else np.zeros(6)
            cost,_,C,L,K,w=normal(data,T,X,c,kind,1.3,5.)
            expect=(C@dx[data.frame,:,None]+L@dl[data.group,:,None])[:,:,0]
            if K is not None:
                expect+=K@dc
            def residual(t):
                return linear(data,changed(T,t*dx),X+t*dl,c+t*dc if K is not None else c,kind,1.3)[0]
            actual=(residual(1.e-6)-residual(-1.e-6))/(2.e-6)
            np.testing.assert_allclose(actual,expect,rtol=5.e-7,atol=2.e-7)

    def test_dense_full_solve(self):
        data,T,X,base=make()
        for kind in ("metric","pinhole","intrinsic"):
            c=np.zeros(6)
            eq=normal(data,T,X,c,kind,1.6,3.)
            dx,dl,dc,cost=solve_step(data,T,base,c,eq,.08,0.)
            _,r,C,L,K,w=eq
            n=len(T)*6
            m=len(X)*3
            d=n+m+(6 if K is not None else 0)
            J=np.zeros((3*len(r),d))
            for i,(frame,landmark) in enumerate(zip(data.frame,data.group,strict=True)):
                J[3*i:3*i+3,6*frame:6*frame+6]=C[i]
                J[3*i:3*i+3,n+3*landmark:n+3*landmark+3]=L[i]
                if K is not None:
                    J[3*i:3*i+3,-6:]=K[i]
            JT=J.T*np.repeat(w,3)
            H=JT@J
            g=JT@r.ravel()
            A,b,p=prior_matrix(T,base,.08)
            H[:n,:n]+=A.toarray()
            g[:n]+=b
            if K is not None:
                H[-6:,-6:]+=np.diag(1./CAL_STD**2)
            full=np.r_[np.zeros(6),np.linalg.solve(H[6:,6:],-g[6:])]
            np.testing.assert_allclose(full,np.r_[dx.ravel(),dl.ravel(),dc][:d],rtol=1.e-6,atol=3.e-9)
            self.assertAlmostEqual(cost,eq[0]+p,places=7)

    def test_reduction(self):
        obs,T,_,truth=make()
        for mode in ("pinhole","metric","intrinsic"):
            result,cal,steps=fit(obs,T,kind=mode,prior=.0001,rounds=8)
            self.assertTrue(all(q["after"]<=q["before"] for q in steps))
            np.testing.assert_array_equal(result[0],T[0])
            self.assertLess(np.linalg.norm(result-truth),np.linalg.norm(T-truth)*.01)

    def test_gauge(self):
        obs,T,_,truth=make()
        shift=changed(np.eye(4)[None],np.array([[.8,-1.,2.,.4,-.1,.07]]))[0]
        x,_,_=fit(obs,T,prior=.08,rounds=10)
        y,_,_=fit(obs,shift@T,prior=.08,rounds=10)
        np.testing.assert_allclose(y,shift@x,rtol=1.e-5,atol=2.e-6)


if __name__=="__main__":
    unittest.main()
