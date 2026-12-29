"""Check the alternating graph equations against an independently materialized least-squares fit."""
import unittest
import torch
from splatgain.v7_shared import incidence,solve


class Shared(unittest.TestCase):
    def problem(self):
        gen=torch.Generator().manual_seed(981)
        def normal(*s):
            return torch.randn(s,generator=gen,dtype=torch.float64)
        ids=torch.tensor([[[0,1],[1,2],[2,0]],[[0,2],[0,1],[1,2]]])
        b=dict(g=normal(3,14)*.03,index=ids,ray=normal(2,3,3),origin=normal(2,3)*.05,
               point=normal(2,3,3)*.03,J=normal(2,3,4,6),A=normal(2,3,4),obs=normal(2,3,4))
        w=(normal(2,3,4).abs(),None,None,normal(2,3).abs()+.6,normal(2,3).abs()+1.)
        mass=normal(2,3,2).abs()*.2
        prior=normal(2,6),normal(2,6).abs()+2.
        return b,w,mass,prior

    def test_graph_equivalent(self):
        b,w,mass,prior=self.problem()
        B=incidence(b)
        def objective(vec):
            x=torch.stack([torch.zeros_like(vec[:6]),vec[:6]])
            v=vec[6:12].view(2,3)
            change=vec[12:].view(3,3)
            points=(B@x[:,None,:,None])[...,0]+b["ray"]*v[...,None]
            new=(b["J"]@x[:,None,:,None])[...,0]+b["A"]*v[...,None]-b["obs"]
            dx=points[:,:,None]+(b["point"][:,:,None]-b["g"][b["index"],:3])/.02-change[b["index"]]
            regular=6.*x.square().sum()+(prior[1]*(x-prior[0]).square()).sum()
            regular=regular+.35*change.square().sum()+.35*(mass*w[3][...,None]*change[b["index"]].square().sum(-1)).sum()
            return regular+(w[0]*new.square()).sum()+(w[4]*v.square()).sum()+(mass*dx.square().sum(-1)).sum()
        zero=torch.zeros(21,dtype=torch.double,requires_grad=True)
        hessian=torch.autograd.functional.hessian(objective,zero)
        rhs=-torch.autograd.grad(objective(zero),zero)[0]
        truth=torch.linalg.solve(hessian,rhs)
        values=[]
        for it in (1,2,3,25):
            x,v,delta,_=solve(b,w,mass,prior,iterations=it)
            self.assertTrue(torch.equal(x[0],x[0]*0))
            full=torch.cat([x[1],v.ravel(),delta.ravel()])
            values.append(float(objective(full)))
        self.assertEqual(values,sorted(values,reverse=True))
        torch.testing.assert_close(full,truth,atol=1.e-9,rtol=1.e-8)

    def test_link_derivative(self):
        b,w,mass,prior=self.problem()
        x=mass.clone().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda x:solve(b,w,x,prior,exclude=True)[:3],(x,)))

    def test_shared_id_and_disconnected_camera(self):
        b,w,mass,prior=self.problem()
        x,_,p,_=solve(b,w,mass,prior)
        new=mass.clone()
        new[0,0,0]=0.
        y,_,q,_=solve(b,w,new,prior)
        self.assertGreater(float((x-y).norm()),1.e-6)
        self.assertGreater(float((p-q).norm()),1.e-6)
        a,_,q,_=solve(b,w,mass*0.,prior,fixed=True)
        self.assertFalse(a.any())
        self.assertFalse(q.any())
