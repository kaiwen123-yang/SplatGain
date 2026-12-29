"""Test the local Jacobian, coupled solve, bounds, zero evidence and the CUDA optical traversal."""
import unittest
import torch
from splatgain.v7_sculpt import estimate,apply,requests,update
from splatgain.v7_stencil import projection


def field(dtype=torch.float64):
    return torch.tensor([[0.,0.,2.,1.,0.,0.,0.,.1,.15,.2,.7,.5,.3,.2]],dtype=dtype)


class SculptTest(unittest.TestCase):
    def test_derivative(self):
        A=torch.tensor([[.91,.24,.35],[-.39,1.33,.24]],dtype=torch.double)
        p=torch.tensor([1.54,-.21],dtype=torch.double)
        x=torch.zeros(7,dtype=torch.double,requires_grad=True)
        d=p-A@x[1:4]
        M=A*x[4:].exp()
        cov=M@M.T+.09*torch.eye(2,dtype=torch.double)
        log_alpha=x[0]-.5*d@torch.linalg.solve(cov,d)
        log_alpha.backward()
        slope,_=projection(A,cov.detach().inverse())
        v=slope@p
        torch.testing.assert_close(x.grad,torch.cat([v.new_ones(1),v,v.square()]))

    def test_regression(self):
        gen=torch.Generator().manual_seed(714)
        R=torch.randn((72,3),generator=gen,dtype=torch.double)
        X=torch.cat([R.new_ones(72,1),R,R.square()],-1)
        target=X.new_tensor([-.2,.09,.03,-.12,.20,-.32,.21])
        H=X.T@X
        q=X.new_zeros(2,38)
        i,j=torch.tril_indices(7,7)
        q[1,:28]=H[i,j]
        q[1,28:35]=H@target
        q[1,35]=72.
        est=estimate(q,ridge=1.e-10)
        torch.testing.assert_close(est[1],target)
        torch.testing.assert_close(est[0],target*0.)
        self.assertTrue((estimate(q,"peak")[:,1:]==0).all())
        self.assertTrue((estimate(q,"shape")[:,:4]==0).all())
        g=field().repeat(2,1)
        y=apply(g,est)
        torch.testing.assert_close(y[0],g[0])
        torch.testing.assert_close(y[1,:3],g[1,:3]+g[1,7:10]*target[1:4])
        torch.testing.assert_close(y[1,7:10],g[1,7:10]*target[4:].exp())
        torch.testing.assert_close(y[1,10],g[1,10]*target[0].exp())

    def test_limits(self):
        g=field()
        q=apply(g,g.new_full((1,7),1000.))
        self.assertTrue((q[:,10]<=1.).all())
        self.assertLess(float(q[0,8]),.31)
        torch.testing.assert_close(g,apply(g,g.new_zeros(1,7)))
        self.assertRaises(ValueError,estimate,g.new_ones(1,4))
        d=g.new_ones(1,3,3)
        p=g.new_zeros(1,3,3,14)
        self.assertEqual(float(requests(p,d)[...,2].sum()),0.)
        self.assertRaises(ValueError,requests,p,d,None,"observed")

    @unittest.skipUnless(torch.cuda.is_available(),"requires the CUDA traversal")
    def test_visible_and_hidden(self):
        g=field(torch.float32).cuda().repeat(3,1)
        g[:,2]=g.new_tensor([1.,2.,3.])
        camera=torch.eye(4,device=g.device)[None]
        K=torch.eye(3,device=g.device)
        i=torch.tensor([[[0]]],device=g.device,dtype=torch.int)
        meta=dict(isect_offsets=i,flatten_ids=i.new_tensor([0,1,2]),tile_size=1,means2d=g.new_full((1,3,2),.5),
                  conics=g.new_tensor([[[1.,0.,1.]]]).repeat(1,3,1),depths=g[None,:,2],opacities=g[None,:,10])
        data=g.new_tensor([[[[2.5,.045,1.]]]])
        out=g.new_zeros(3,38)
        update(meta,g,camera,K,data,out)
        torch.testing.assert_close(out[0],out[1])
        torch.testing.assert_close(out[2],out[2]*0.)
        v=g[0,10]
        torch.testing.assert_close(out[0,28],v*torch.log(-torch.expm1(-.5*data[0,0,0,1])/v))
        self.assertTrue((estimate(out)[:2,0]<0.).all())


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
