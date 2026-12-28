import unittest
import numpy as np
import torch
from splatgain.v5_layers import eliminate,transport,multiply,LayerUpdate
from splatgain.v5_wire import encode,decode


def data(n=3,k=4):
    torch.manual_seed(7)
    d=lambda *s:torch.randn(*s,dtype=torch.double)
    return dict(error=d(n,k,4,6),J=d(n,k,4,6,6),derivative=d(n,k,4,6),
           weight=torch.rand(n,k,4,6,dtype=torch.double),active=d(n,k,4)>-.6)


class V5(unittest.TestCase):
    def test_full_solve(self):
        b=data()
        a=torch.randn(3,4,4,11,dtype=torch.double)
        x,u,m=eliminate(b,a)
        self.assertEqual(m.shape,(3,4,30))
        self.assertTrue((x[0]==0.).all())
        for i in (1,2):
            raw=a[i]
            I=torch.eye(16,dtype=torch.double).repeat_interleave(6,0)
            L=I*b["derivative"][i].flatten()[:,None]
            J=b["J"][i].reshape(-1,6)
            w=(b["weight"][i]*(.1+1.8*raw[...,0].sigmoid()[...,None])).flatten()
            A=torch.cat([J,L],1)
            rhs=A.T@(w*b["error"][i].flatten())
            prior=(1.+3*raw[...,1].sigmoid()).flatten()
            rhs[6:]+=prior*(.5*raw[...,2].tanh()*b["active"][i]).flatten()
            H=A.T@(A*w[:,None])+torch.diag(torch.cat([w.new_full((6,),8),prior]))
            torch.testing.assert_close(torch.linalg.solve(H,rhs),torch.cat([x[i],u[i].flatten()]))

    def test_null_measurements_and_anchor(self):
        b=data()
        b["weight"].zero_()
        r=torch.zeros(3,4,4,11,dtype=torch.double)
        x,u,_=eliminate(b,r)
        self.assertTrue((x==0.).all() and (u==0.).all())

    def test_cross_tile(self):
        b=data()
        r=torch.zeros(3,4,4,11,dtype=torch.double,requires_grad=True)
        x,u,_=eliminate(b,r)
        g=torch.autograd.grad(u[1,1,0],r)[0]
        self.assertGreater(float(g[1,0].abs().sum()),0.)
        self.assertEqual(float(g[2].abs().sum()),0.)

    def test_differentiation(self):
        b=data(2,1)
        r=torch.randn(2,1,4,3,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a:eliminate(b,a),r,fast_mode=True))

    def test_identity(self):
        b=data()
        b.update(xyz=torch.rand(3,4,4,3),rays=torch.rand(3,4,4,3),origin=torch.rand(3,3))
        p,q=transport(b,torch.zeros(3,6),torch.zeros(3,4,4))
        torch.testing.assert_close(p,b["xyz"])
        torch.testing.assert_close(multiply(q,q),q)

    def test_wire(self):
        rng=np.random.default_rng(7)
        g=rng.random((200,14),dtype="f")
        g[:,7:10]+=.001
        g[:,3:7]-=.5
        g[:,3:7]/=np.linalg.norm(g[:,3:7],axis=1)[:,None]
        buf=encode(g)
        restored=decode(buf)
        self.assertEqual(len(buf),20*len(g)+72)
        self.assertLess(np.max(abs(g[:,:3]-restored[:,:3])),1.e-5)
        self.assertGreater(abs((g[:,3:7]*restored[:,3:7]).sum(1)).min(),.99999)
        self.assertLess(np.max(abs(g[:,7:10]-restored[:,7:10])),.0005)
        self.assertLess(np.max(abs(g[:,10:]-restored[:,10:])),.002)
        with self.assertRaises(ValueError):
            decode(buf[:-1])
        with self.assertRaises(ValueError):
            decode(buf[:41]+bytes([buf[41]^1])+buf[42:])
        g[0,8]=0.
        with self.assertRaises(ValueError):
            encode(g)
