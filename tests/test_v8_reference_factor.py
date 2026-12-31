import unittest

import torch

from splatgain.v8_reference_factor import residual,reduced,factors,centered,direct
from splatgain.v8_owned_solve import energy,solve
from splatgain.v8_write_pose import pose_step


class TestFactor(unittest.TestCase):
    def setUp(self):
        self.rng=torch.Generator().manual_seed(420)
        self.x=lambda *s:torch.randn(s,generator=self.rng,dtype=torch.double)

    def test_six_camera_derivatives_on_shifted_pair(self):
        eye=torch.eye(4,dtype=torch.double).repeat(3,1,1)
        A=pose_step(eye,self.x(3,6)*.37)
        B=pose_step(eye,self.x(3,6)*.27)
        xyz=self.x(3,12,3)*.023
        xyz[...,2]+=1.4
        k=(111.,133.,45.4,38.1)
        image=self.x(3,85,90,2)*.005
        image[...,0]+=1.4
        light=self.x(3,12)
        fn=lambda q:residual(A,pose_step(B,q),xyz,light,image,k)
        zero=torch.zeros((3,6),dtype=torch.double)
        _,J,ok=fn(zero)
        self.assertTrue(ok.all())
        for i in range(6):
            h=zero.clone()
            h[:,i]=1.e-6
            fd=(fn(-h)[0]-fn(h)[0])/2.e-6
            torch.testing.assert_close(fd,J[...,i],atol=2.e-8,rtol=2.e-7)

    def test_brightness_marginal(self):
        J=self.x(2,42,6)
        z,w,u=self.x(2,42),self.x(2,42).abs(),self.x(2,6)
        S=reduced(z,J,w,1.2)
        q=z-(J@u[...,None]).squeeze(-1)
        offset=(w*q).sum(1)/(1.2+w.sum(1))
        optimum=(w*(q-offset[:,None]).square()).sum(-1)+1.2*offset.square()
        step=torch.cat((u,-torch.ones_like(u[:,:1])),1)
        torch.testing.assert_close(((step[:,None]@S)@step[...,None]).flatten(),optimum)
        self.assertGreater(float(torch.linalg.eigvalsh(S).min()),0.)

    def test_fixed_switch_matches_joint_normal_equation(self):
        r,j=self.x(2,16),self.x(2,16,6)
        w,lam,mu,p=[.1+self.x(*r.shape).sigmoid() for _ in range(4)]
        lo,hi=torch.zeros_like(p),torch.ones_like(p)
        d=self.x(2,6).exp()
        a=self.x(2,25,7)
        M=a.transpose(1,2)@a
        y=centered(r,j,w,lam,mu,p,d,lo,hi,M,steps=0)
        t=w*(1-p.clamp(0.,1.)).square()
        gamma=t*lam/(t+lam)
        H=torch.diag_embed(d)+M[:,:6,:6]+j.transpose(1,2)@(j*gamma[...,None])
        g=M[:,:6,6:]+j.transpose(1,2)@(gamma*r)[...,None]
        torch.testing.assert_close(y.twist,torch.linalg.solve(H,g).squeeze(-1))
        trial=energy(r,j,y.twist,y.old,y.new,w,lam,mu,p,d)
        u=torch.cat((y.twist,-torch.ones_like(y.twist[:,:1])),1)
        torch.testing.assert_close(y.energy,trial+.5*(u[:,None]@M@u[...,None]).flatten())
        self.assertTrue(torch.autograd.gradcheck(
            lambda x:centered(r,j,w,lam,mu,p,x,lo,hi,M,steps=2).twist,(d.requires_grad_(),)))

    def test_zero_information_preserves_coupled_action(self):
        r,j=self.x(2,22),self.x(2,22,6)
        w,lam,mu,p=[self.x(*r.shape).sigmoid() for _ in range(4)]
        args=(r,j,w,lam,mu,p,self.x(2,6).exp(),torch.zeros_like(p),torch.ones_like(p))
        before=solve(*args)
        after=centered(*args,r.new_zeros((2,7,7)))
        for a,b in zip(before,after,strict=True):
            torch.testing.assert_close(a,b,atol=1.e-10,rtol=1.e-9)

    def test_planar_photometric_and_depth_limits(self):
        pose=torch.eye(4).repeat(6,1,1)
        prior=pose[4:].clone()
        prior[:,2,3]=.01
        z=torch.full((6,32,32),1.5)
        rgb=torch.full((6,32,32,3),.5)
        args=(prior,pose,torch.arange(4,6),torch.arange(4),z,rgb,(30.,30.,15.5,15.5))
        geom,photo,hits,_=factors(*args)
        self.assertTrue((hits>0).all())
        self.assertEqual(float(photo.abs().max()),0.)
        delta=direct(geom,1.e-3)
        self.assertTrue((delta[:,2]>.249).all() and (delta[:,2]<.251).all())
        z[:4].zero_()
        geom,photo,hits,_=factors(*args)
        self.assertEqual(float((geom+photo).abs().max()),0.)
        self.assertEqual(int(hits.sum()),0)
