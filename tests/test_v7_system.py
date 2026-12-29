import unittest
import torch
from splatgain.v7_system import normal,schur,conditional
from experiments.v7_data import attribution


class Causes(unittest.TestCase):
    def setUp(self):
        g=torch.Generator().manual_seed(35)
        def v(*s):
            return torch.randn(2,5,*s,dtype=torch.float64,generator=g)
        self.b=dict(J=v(6,6),L=v(6),A=v(6),B=v(6),obs=v(6),before=v(6),resid=v(),match=v()>-1)
        self.w=[k.abs()+.1 for k in (v(6),v(6),v(),v(),v())]

    def system(self,i,remove=-1):
        # Independent construction as a stack of scalar, weighted equations.
        b={k:v[i] for k,v in self.b.items()}
        w,q,l,lo,ln=[v[i]for v in self.w]
        extra=6 if i else 0
        rows=[]
        def add(t,val,weight,j=None,u=0,v=0):
            r=torch.zeros(extra+11,dtype=torch.float64)
            if t is not None and i:
                r[:6]=t
            if j is not None:
                r[extra+2*j]=u
                r[extra+2*j+1]=v
            r[-1]=val
            rows.append(r*float(weight)**.5)
        for k in range(extra):
            add(torch.eye(6)[k],0,6)
        for j in range(5):
            add(None,0,lo[j],j,1.,0.)
            add(None,0,ln[j],j,0.,1.)
            if j==remove:
                continue
            for k in range(6):
                add(b["J"][j,k],b["obs"][j,k],w[j,k],j,0.,b["A"][j,k])
                add(None,b["before"][j,k],q[j,k],j,b["B"][j,k],0.)
            add(b["L"][j],b["resid"][j],l[j],j,-1.,1.)
        stack=torch.stack(rows)
        return torch.linalg.lstsq(stack[:,:-1],stack[:,-1]).solution

    def test_dense_and_deletion(self):
        x,uv,alt=schur(self.b,self.w,leave=True)
        for i in range(2):
            ref=self.system(i)
            torch.testing.assert_close(ref[-10:],uv[i].flatten(),atol=1.e-10,rtol=1.e-9)
            if i:
                torch.testing.assert_close(ref[:6],x[i],atol=1.e-10,rtol=1.e-9)
                for j in range(5):
                    torch.testing.assert_close(self.system(i,j)[:6],alt[i,j],atol=1.e-10,rtol=1.e-9)
            else:
                self.assertEqual(float(alt[0].abs().max()+x[0].abs().max()),0.)

    def test_no_self_response(self):
        a=schur(self.b,self.w,leave=True)[2]
        self.b["J"][1,2]*=2.
        self.b["obs"][1,2]+=4.
        b=schur(self.b,self.w,leave=True)[2]
        torch.testing.assert_close(a[1,2],b[1,2],atol=1.e-10,rtol=1.e-9)
        self.assertGreater(float((a[1,3]-b[1,3]).norm()),1.e-4)

    def test_gradient(self):
        def f(u):
            w=[self.w[0],self.w[1],self.w[2]*u,self.w[3],self.w[4]]
            x,uv,alt=schur(self.b,w,leave=True)
            return x,uv,conditional(self.b,w,alt)[0]
        self.assertTrue(torch.autograd.gradcheck(f,torch.ones(1,dtype=torch.double,requires_grad=True)))

    def test_shapley(self):
        b=torch.randn(3,8)
        v=[b+int(s&1)+2*int(bool(s&2))+3*int(bool(s&4))+6*int((s&3)==3)for s in range(8)]
        a=attribution(v)
        torch.testing.assert_close(a,a.new_tensor([4.,5.,3.]).expand_as(a))
        torch.testing.assert_close(a.sum(-1),v[-1]-v[0])
