import unittest
import numpy as np
import torch
from scipy.optimize import minimize as reference
from splatgain.v3z_guard import Profile,mm,cost,radial,trust_step,minimize
from splatgain.v3z_actions import STEP
from splatgain.v3z_schur import system


class TestGuard(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(593)
        def pos():
            v=torch.randn(3,6,6,dtype=torch.double)
            return v@v.transpose(1,2)+torch.eye(6,dtype=v.dtype)*.5
        self.H,self.S=pos(),pos()
        self.t=torch.randn(3,6,dtype=torch.double)
        self.b=torch.randn_like(self.t)*5.

    def test_kkt_and_direct_minimization(self):
        H,S,t,b=self.H,self.S,self.t,self.b
        x,lam = Profile(H,S,t).camera(b)
        self.assertTrue((cost(S,t,x)<1.e-9).all())
        self.assertTrue((lam>0.).any())
        torch.testing.assert_close(mm(H,x)-b+lam*(mm(S,x)-t),torch.zeros_like(b),atol=1.e-8,rtol=0.)
        self.assertLess(float((lam[:,0]*cost(S,t,x)).abs().max()),1.e-7)
        for A,C,f,q,y in zip(H.numpy(),S.numpy(),b.numpy(),t.numpy(),x.numpy(),strict=True):
            r=reference(lambda w:.5*w@A@w-f@w,np.zeros(6),jac=lambda w:A@w-f,
                        constraints=dict(type="ineq",fun=lambda w:q@w-.5*w@C@w,jac=lambda w:q-C@w),
                        method="SLSQP",options={"ftol":1.e-10,"maxiter":500})
            np.testing.assert_allclose(y,r.x,rtol=3.e-5,atol=2.e-5)

    def test_zero_and_interior(self):
        x,_=Profile(self.H,self.S,self.t*0).camera(self.b)
        self.assertFalse(x.any())
        c=torch.linalg.solve(self.S,self.t[...,None])[...,0]
        x,lam=Profile(self.H,self.S,self.t).camera(mm(self.H,c))
        torch.testing.assert_close(c,x)
        self.assertFalse(lam.any())

    def test_gradient_of_profile(self):
        f=self.b.clone().requires_grad_()
        t=self.t.clone().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda b,r:Profile(self.H,self.S,r).camera(b)[0],
                                                (f,t),eps=2.e-5,atol=3.e-5,rtol=3.e-4))

    def test_shared_limiting_preserves_constraint(self):
        x=radial(self.S,self.t,self.b*50)
        y=trust_step(x)
        self.assertTrue((cost(self.S,self.t,y/y.new_tensor(STEP))<=1.e-10).all())
        self.assertLessEqual(float(y[:,:3].norm(dim=1).max()),.100001)
        self.assertLessEqual(float(y[:,3:].norm(dim=1).max()),.060001)

    def test_update_decreases_true_restricted_objective(self):
        r=torch.randn(3,7,50,9,dtype=torch.double)
        p=system(r.transpose(-1,-2)@r)
        old=torch.full((3,),float("inf"))
        for k in range(7):
            z,a=minimize(p,self.S,self.t,cap=5,iterations=k)
            force=p["f"]-mm(p["U"].transpose(1,2),a.flatten(1))
            v=cost(p["H"],force,z)+cost(p["L"],p["d"],a).sum(1)
            self.assertTrue((v<=old+1.e-9).all())
            self.assertTrue((cost(self.S,self.t,z)<=1.e-9).all())
            self.assertTrue(((a>0).sum(1)<=5).all())
            old=v
