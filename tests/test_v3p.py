"""Numerical, visibility, source and transaction controls for v3p."""
import os,unittest
from unittest.mock import patch
import numpy as np
import torch
from splatgain.v3p_solve import G,K,solve,factors,select,subset,allocation


class Physics(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(57)
        # Last column is the common residual. Local variables are specific to an alternative.
        D=torch.randn(G,K,14,10,dtype=torch.double)*.01
        D[...,:6]=D[:,:1,:,:6]
        D[...,9]=D[:,:1,:,9]
        D[:,:4,:,7]=0
        self.D=D
        self.f=dict(legal=torch.ones(G,K,dtype=torch.bool),allow=torch.tensor(1.),
                    moment=D.transpose(-2,-1)@D)

    def test_schur_vs_full_normal_system(self):
        plan=select(torch.randn(G,K),self.f['legal'])
        z=torch.zeros(G,9,dtype=torch.double)
        x,u,_=solve(self.f,factors(self.f,z),allocation(plan).double())
        groups=torch.where(plan>=0)[0].tolist()
        design=self.D.new_zeros(G,14,6+len(groups)*2)
        design[:,:,:6]=self.D[:,0,:,:6]
        y=self.D[:,0,:,9].clone()
        for j,i in enumerate(groups):
            data=self.D[i,plan[i]]
            design[i,:,6+2*j:8+2*j]=data[:,6:8]
            y[i]=data[:,8]
        a=design.flatten(0,1)
        out=torch.linalg.solve(a.T@a+torch.eye(a.shape[1],dtype=a.dtype),a.T@y.flatten())
        torch.testing.assert_close(x,out[:6],rtol=1e-7,atol=1e-9)
        torch.testing.assert_close(u[groups,plan[groups]],out[6:].reshape(-1,2),rtol=1e-7,atol=1e-9)

    def test_gradients_enter_damping(self):
        par=torch.zeros(G,9,dtype=torch.double,requires_grad=True)
        x,d,b=solve(self.f,factors(self.f,par),torch.full((G,K),.05,dtype=torch.double))
        (x.square().sum()+d.square().sum()+b.square().mean()).backward()
        self.assertTrue(torch.isfinite(par.grad).all())
        self.assertTrue((par.grad.abs().sum(0)>0).all())

    def test_frozen_camera_and_zero_child(self):
        f=dict(self.f,allow=torch.tensor(0.))
        p,local,_=solve(f,factors(f,torch.zeros(G,9,dtype=torch.double)),torch.zeros(G,K,dtype=torch.double))
        self.assertEqual(float(p.abs().max()),0.)
        self.assertEqual(float(local[:,:4,1].abs().max()),0.)

    def test_one_action_per_source_and_budget(self):
        with patch.dict(os.environ,{'DATA':'.'}):
            from experiments.v3p_act import exposed
        for birth in [True,False]:
            for _ in range(20):
                score=torch.randn(G,K)
                mask=self.f['legal'].clone()
                mask[-6:]=False
                a=select(score,mask,birth)
                b=subset(a,torch.randn(G),birth)
                self.assertTrue(((a==b)|(b<0)).all())
                self.assertEqual(int((a>=0).sum()*2+(a>=4).sum()),64)
                self.assertEqual(int((b>=0).sum()*2+(b>=4).sum()),48)
                self.assertFalse((a[-6:]>=0).any())
                obs=torch.rand(G,2)
                r=exposed(a,obs)
                self.assertTrue(torch.equal(r[:,:,0],allocation(a)))
                self.assertFalse(r[allocation(a)==0].any())

    def test_duplicate_locations_are_forbidden(self):
        allowed=torch.zeros(G,K,dtype=torch.bool)
        allowed[:27]=True
        with self.assertRaises(ValueError):select(torch.randn(G,K),allowed)


if __name__=='__main__':unittest.main()
