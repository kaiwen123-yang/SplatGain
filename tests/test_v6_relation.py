import unittest
import torch
from splatgain.v6_relation import deletion,lifted,RelationUpdate
from tests.test_v5_layers import data
from experiments.v6_data import ridge


class RelationTests(unittest.TestCase):
    def test_all_row_deletions(self):
        # Brute-force normal systems after actually excluding each observation.
        b=data(n=2,k=2)
        r=torch.randn(2,2,4,11,dtype=torch.double)
        e,h,d,_=deletion(b,r)
        self.assertTrue(((h>=0)&(h<1)).all())
        for j in range(2):
            w=(b["weight"][j]*(.1+1.8*r[j,...,0].sigmoid()[...,None])).flatten()
            y=b["error"][j].flatten()
            a=1+3*r[j,...,1].sigmoid().flatten()
            m=(.5*r[j,...,2].tanh()*b["active"][j]).flatten()
            A=torch.eye(8,dtype=r.dtype).repeat_interleave(6,0)*b["derivative"][j].reshape(-1,1)
            if j:
                A=torch.cat([b["J"][j].reshape(-1,6),A],1)
                a=torch.cat([a.new_full((6,),8),a])
                m=torch.cat([m.new_zeros(6),m])
            for i in range(len(y)):
                revised=w.clone()
                revised[i]=0
                L=A.T@(A*revised[:,None])+torch.diag(a)
                t=torch.linalg.solve(L,A.T@(revised*y)+a*m)
                self.assertAlmostEqual(float(e[j].flatten()[i]),float(y[i]-A[i]@t),places=10)
        self.assertTrue(torch.allclose(d,e*(1-h)))

    def test_degenerate_row(self):
        b=data(n=2,k=1)
        b["weight"].zero_()
        e,h,_,_=deletion(b,torch.zeros(2,1,4,11,dtype=torch.double))
        torch.testing.assert_close(e,b["error"])
        self.assertTrue((h==0).all())

    def test_derivative(self):
        b=data(2,1)
        raw=torch.randn(2,1,4,3,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda t:deletion(b,t)[:2],raw,fast_mode=True))

    def test_ridge(self):
        z=torch.full((1,64,64),2.)
        z[0,31,31]=1.
        center=31*64+31
        hits,s=ridge(z,torch.tensor([[0]]))
        self.assertEqual(int((s>0).sum()),1)
        self.assertEqual(int(hits[0,s[0]>0,0]),center)
        _,s=ridge(z,torch.tensor([[center]]))
        self.assertEqual(int((s>0).sum()),0)
        z[0,31,31]=0.
        _,s=ridge(z,torch.tensor([[0]]))
        self.assertEqual(int((s>0).sum()),0)

    def test_occlusion(self):
        b=dict(weight=torch.ones(1,2,4,6),through=torch.zeros(1,2,4,6,dtype=torch.bool),
               ridge=torch.zeros(1,2,dtype=torch.bool),witness=torch.zeros(1,2,3,3),
               reliable=torch.ones(1,2,4,dtype=torch.bool))
        a=lifted(b,torch.zeros(1,2,4,11),torch.ones(1,2,4),"on")
        self.assertTrue((a[...,0]==0).all())
        b["through"][...,0,:]=True
        a=lifted(b,torch.zeros(1,2,4,11),torch.ones(1,2,4),"on")
        self.assertTrue((a[...,0]>0).all())
        a=lifted(b,torch.zeros(1,2,4,11),torch.ones(1,2,4),"retain")
        self.assertTrue((a[...,0]==0).all())
