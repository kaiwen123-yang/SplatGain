import unittest

import numpy as np
import torch
from scipy.optimize import minimize

from splatgain.v8_bound import solve,action,interval


def fixture(seed=24,groups=3,rays=12):
    gen=torch.Generator().manual_seed(seed)
    def rand(*dims):
        return torch.rand(groups,rays,*dims,dtype=torch.double,generator=gen)
    return (6*rand()-3,rand(6)*1.8-.9,6*rand()-3,.35+rand(),.5+rand()*4,
            .2+rand()*1.5,rand(),2.+rand()[:,:6],.12+rand()*.09,.65+rand()*.23,.45+rand())


class ActiveSet(unittest.TestCase):
    def test_primal_comparison(self):
        args=fixture()
        sol=solve(*args,steps=16)
        self.assertLess(sol.stationarity.max().item(),1.e-10)
        for k in range(len(sol.twist)):
            r,j,b,w,lam,mu,p,d,lo,hi,cap=(x[k].numpy()for x in args)
            n=len(r)
            def f(t):
                xi,old,u=np.split(t,[6,6+n])
                v=r-j@xi-old-b*u
                q=np.clip(w*v,-cap,cap)
                cost=np.sum(q*v-.5*q**2/w+.5*lam*old**2+.5*mu*(u-p)**2)+.5*(d*xi)@xi
                grad=np.r_[d*xi-j.T@q,lam*old-q,mu*(u-p)-b*q]
                return cost,grad
            ref=minimize(f,np.r_[np.zeros(6+n),p.clip(lo,hi)],method="L-BFGS-B",jac=True,
                         bounds=[(None,None)]*(6+n)+list(zip(lo,hi)),options=dict(ftol=1.e-15,gtol=1.e-9))
            self.assertTrue(ref.success)
            actual=np.r_[sol.twist[k].numpy(),sol.old[k].numpy(),sol.new[k].numpy()]
            np.testing.assert_allclose(actual,ref.x,rtol=0.,atol=2.e-6)
            self.assertAlmostEqual(f(actual)[0],ref.fun,places=10)

    def test_endpoint_message_is_an_implicit_derivative(self):
        args=list(fixture())
        sol=solve(*args,steps=14)
        self.assertGreater((sol.active.abs()*sol.stiffness).sum().item(),0.)
        self.assertGreater((sol.stiffness==0).sum().item(),0)
        self.assertGreater((sol.cross-sol.cross.transpose(1,2)).abs().max().item(),1.e-4)
        self.assertEqual(torch.diagonal(sol.cross,dim1=1,dim2=2).count_nonzero().item(),0)
        for col in range(args[0].shape[1]):
            def perturbed(delta):
                values=list(args)
                values[8]=args[8].clone()
                values[9]=args[9].clone()
                values[8][:,col]+=delta
                values[9][:,col]-=delta
                return solve(*values,steps=14).force
            eps=1.e-5
            diff=args[2]*(perturbed(eps)-perturbed(-eps))/(2*eps)
            diff[:,col]=0
            torch.testing.assert_close(diff,sol.cross[:,:,col],atol=2.e-8,rtol=2.e-6)

    def test_log_odds_message(self):
        args=list(fixture())
        sol=solve(*args,steps=14)
        self.assertGreater((sol.odds.abs()*(sol.active==0)[:,None,:]).sum().item(),0.)
        for col in range(args[0].shape[1]):
            def shift(delta):
                values=list(args)
                for index in (6,8,9):
                    v=args[index].clone()
                    v[:,col]=(torch.logit(v[:,col])+delta).sigmoid()
                    values[index]=v
                return solve(*values,steps=14).force
            eps=1.e-5
            diff=args[2]*(shift(eps)-shift(-eps))/(2*eps)
            diff[:,col]=0
            torch.testing.assert_close(diff,sol.odds[:,:,col],atol=2.e-8,rtol=2.e-6)

    def test_gradients_away_from_kinks(self):
        args=[v.requires_grad_()for v in fixture(groups=1,rays=7)]
        def fun(*a):
            v=solve(*a,steps=12)
            return torch.cat((v.twist,v.old,v.new,v.force,v.cross.flatten(1),v.pressure,v.odds.flatten(1)),1)
        self.assertTrue(torch.autograd.gradcheck(fun,tuple(args),fast_mode=True,atol=1.e-5,rtol=2.e-4))

    def test_interval_and_fixed_pose(self):
        x=torch.rand(1,64,2,6)
        x[...,1]*=1.-x[...,0]
        l,h=interval(x)
        self.assertTrue(((l>=0)&(l<=h)&(h<=1)).all())
        sol=solve(*fixture(),movable=False)
        self.assertTrue(all((a==0).all()for a in (sol.twist,sol.cross,sol.leverage)))

    def test_zero_gap_and_quadratic_reduction(self):
        from splatgain.v8_schur import eliminate
        args=list(fixture())
        args[2][:,0]=0
        args[8].fill_(-200.)
        args[9].fill_(200.)
        args[10].fill_(1.e5)
        old=eliminate(*args[:8])
        new=solve(*args)
        for key in ("twist","old","force","new","leverage"):
            torch.testing.assert_close(getattr(old,key),getattr(new,key),rtol=1.e-9,atol=1.e-10)
        self.assertEqual(new.cross.count_nonzero().item(),0)
        self.assertTrue((new.new[:,0]==args[6][:,0]).all())


if __name__=="__main__":
    unittest.main()
