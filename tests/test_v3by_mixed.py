import unittest
import torch

from splatgain.v3au_rays import Packet
from splatgain.v3bl_contact import Contact, strengths
from splatgain.v3by_mixed import camera, optical, chart, ray_rows, route, rescale


def fixture(seed=31, dtype=torch.float64):
    gen=torch.Generator().manual_seed(seed)
    def normal(*shape):
        return torch.randn(*shape,generator=gen,dtype=dtype)
    q=normal(4,9)
    q[2,6:]=-torch.inf
    probabilities=q.softmax(1)
    states=torch.cartesian_prod(torch.tensor([0.,.45,.90],dtype=dtype),torch.tensor([-.25,0.,.75],dtype=dtype))
    c=Contact(normal(8,3),normal(8),normal(8).sigmoid(),torch.zeros(9,dtype=dtype)).check()
    i=torch.tensor([0,1,2,3, 0,2, 1,3, 1])
    r=torch.tensor([0,0,0,0, 1,1, 2,2, 3])
    A=normal(len(i),2,9).sigmoid().cumprod(1)
    packet=Packet(r,i,A,normal(4).sigmoid()+1.,4,1)
    return probabilities,states,c,packet,normal(4,8,5)


def explicit(p,states,c,data):
    def profiled(q):
        w=(q@strengths(states)).flatten()*c.precision
        G=c.direction
        H=G.T@(w[:,None]*G)+torch.eye(G.shape[1],dtype=p.dtype)
        x=-torch.linalg.solve(H,G.T@(w*c.error))
        return .5*(x.square().sum()+w@(c.error+G@x).square())
    def expected(q):
        terms=(q[data.tile,None,:]*data.survival).sum(-1)
        return sum(weight*(terms[data.ray==r,0].prod()-terms[data.ray==r,1].prod())
                   for r,weight in enumerate(data.weight))
    C=torch.block_diag(*chart(p))
    def hessian(f):
        H=torch.autograd.functional.hessian(f,p).reshape(p.numel(),-1)
        return C.T@H@C
    return -hessian(profiled),hessian(expected)


class TestMixedActionDerivatives(unittest.TestCase):
    def test_chart_on_faces(self):
        a=fixture()[0]
        p=torch.cat((a,torch.eye(9,dtype=a.dtype)),0)
        C=chart(p)
        torch.testing.assert_close(C@C.transpose(1,2),torch.diag_embed(p)-p[:,:,None]*p[:,None,:],rtol=1.e-12,atol=1.e-14)
        torch.testing.assert_close(C.sum(1),torch.zeros_like(C[:,0]),rtol=0.,atol=1.e-14)
        self.assertEqual(int(torch.count_nonzero(C[4:])),0)
        with self.assertRaises(ValueError):
            chart(p[:,:8])

    def test_dense_second_derivatives_and_sign(self):
        for seed in (3,11,32):
            p,s,c,a,V=fixture(seed)
            H,J=explicit(p,s,c,a)
            ii=torch.arange(H.shape[0])//8
            blocks=ii[:,None]==ii[None]
            self.assertLess(float(J[blocks].abs().max()),1.e-12)
            self.assertGreater(float(H[~blocks].abs().max()),1.e-6)
            self.assertGreater(float(J[~blocks].abs().max()),1.e-6)
            for A,B in ((camera(c,p,s,chart(p),V),H.masked_fill(blocks,0.)),
                        (camera(c,p,s,chart(p),V,diagonal=True),H.masked_fill(~blocks,0.)),
                        (optical(a,p,chart(p),V,normalize=False,columns=2),J)):
                torch.testing.assert_close(A.flatten(0,1),B@V.flatten(0,1),rtol=1.e-10,atol=1.e-12)

    def test_isolation_and_transpose(self):
        p,s,c,a,V=fixture()
        C=chart(p)
        for op in (lambda x:camera(c,p,s,C,x),lambda x:optical(a,p,C,x)):
            U=V.roll(1,dims=0)
            torch.testing.assert_close((op(U)*V).sum(),(op(V)*U).sum(),rtol=1.e-12,atol=1.e-14)
            for k in range(4):
                Q=V*0.
                Q[k]=V[k]
                self.assertLess(float(op(Q)[k].abs().max()),1.e-12)

    def test_absent_unobserved_and_opaque(self):
        p,s,c,a,V=fixture()
        c.precision.zero_()
        self.assertEqual(int(camera(c,p,s,chart(p),V).count_nonzero()),0)
        a.survival[0]=0.
        u=ray_rows(a,p,chart(p))
        self.assertEqual(int(u[:4].count_nonzero()),0)
        self.assertLessEqual(float(u.norm(dim=2).max()),1.+1.e-14)
        a.survival.fill_(1.e-306)
        self.assertTrue(bool(torch.isfinite(optical(a,p,chart(p),V)).all()))
        self.assertTrue(bool(torch.isfinite(rescale(V*0.,1.e-4)).all()))

    def test_gradient_through_both_maps(self):
        p,s,c,a,V=fixture()
        valid=p>0.
        scores=p.clamp_min(1.e-5).log().requires_grad_()
        def evaluate(z):
            q=z.masked_fill(~valid,-torch.inf).softmax(-1)
            C=chart(q)
            u=camera(c,q,s,C,V)
            v=optical(a,q,C,V)
            return (u*V).sum()+2.*(v*V).sum()
        exact=torch.autograd.grad(evaluate(scores),scores)[0]
        self.assertTrue(bool(torch.isfinite(exact).all()))
        self.assertEqual(int(exact[~valid].count_nonzero()),0)
        d=torch.linspace(-2.,3.,scores.numel(),dtype=scores.dtype).reshape_as(scores)**2
        h=1.e-6
        delta=(evaluate(scores+h*d)-evaluate(scores-h*d))/(2*h)
        torch.testing.assert_close((exact*d).sum(),delta,atol=1.e-9,rtol=1.e-6)

    def test_message_interventions(self):
        p,s,c,a,V=fixture(dtype=torch.float32)
        z=V.reshape(1,4,40)
        def f(code):
            return route(c,a,p,s,z,switch=code)[0]
        u=f("none")
        self.assertTrue(u.abs().max()>.01)
        torch.testing.assert_close(f("shift"),u.roll(1,dims=1))
        torch.testing.assert_close(f("reverse"),-u)
        torch.testing.assert_close(f("no_camera")+f("no_ray"),u)
        self.assertEqual(int(f("silent").count_nonzero()),0)


if __name__=="__main__":
    unittest.main()
