"""Verify conditional feasibility, zero-support exclusions and saturation-aware gradients."""
import unittest
import torch
from splatgain.v7_bounds import bounds,combined,cost,separate


class Bounds(unittest.TestCase):
    def test_interval_matches_direct_compositing(self):
        gen=torch.Generator().manual_seed(130)
        f,b,g,t,e=torch.rand(5,600,1,generator=gen,dtype=torch.double).unbind()
        f=.3+2*f
        r=f+.05+g*.7
        target=f-.1+t*(r-f+.20)
        tol=e*.097+.003
        tau=torch.linspace(0.,8.,161,dtype=f.dtype)[None,:]
        for coverage in (.5,.8,.25):
            l,h,ok=bounds(f,b,r,target,tol,coverage=coverage)
            z,a=combined(tau,f,b,r)
            expected=(a>=coverage)&((z-target).abs()<=tol)
            predicted=ok&(tau>=l)&(tau<=h)
            self.assertTrue(torch.equal(predicted,expected))
            self.assertTrue((l[ok]<=h[ok]).all())

    def test_no_opening_with_inadequate_background_support(self):
        f=torch.tensor([1.,1.,1.,1.,1.])
        b=torch.tensor([.01,0.,.5,.90,.9])
        r=torch.tensor([2.,2.,2.,2.,0.])
        lo,hi,ok=bounds(f,b,r,2.,.05)
        self.assertEqual(ok.tolist(),[False,False,True,True,False])
        self.assertLess(float(hi[2]),float(hi[3]))
        self.assertEqual(float(lo[2]),0.)
        q=hi+.2
        q.requires_grad_()
        cost(q,lo,hi,ok).sum().backward()
        self.assertEqual((q.grad>0).tolist(),ok.tolist())
        _,h,good=bounds(f,b,r,1.,.05)
        self.assertTrue(torch.isinf(h[good]).all())
        self.assertTrue(good[0])

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA")
    def test_back_layer_and_dense_gradient(self):
        torch.manual_seed(137)
        b,H,W,n=2,6,9,20
        uv=torch.rand(b,n,2,device="cuda")*2.+2.
        co=torch.rand(b,n,3,device="cuda")*.2+uv.new_tensor([.6,-.1,.5])
        a=.4+.5*torch.rand(b,n,device="cuda")
        z=torch.linspace(.35,2.,n,device="cuda")[None].expand(b,-1)
        cut=torch.rand(b,H,W,device="cuda")*.8+.7
        meta=dict(means2d=uv,conics=co,depths=z,opacities=a,tile_size=16,
             isect_offsets=torch.tensor([0,n],device="cuda",dtype=torch.int32),
             flatten_ids=torch.arange(b*n,device="cuda",dtype=torch.int32))
        for x in (uv,co,a):
            x.requires_grad_()
        tau,F,B,R=separate(meta,cut)
        self.assertTrue(tau.requires_grad and not (F.requires_grad or B.requires_grad or R.requires_grad))
        y,x=torch.meshgrid(torch.arange(H,device="cuda"),torch.arange(W,device="cuda"),indexing="ij")
        u,v=(uv[:,:,None,None]-torch.stack([x,y],-1)-.5).unbind(-1)
        c,d,e=co[:,:,None,None].unbind(-1)
        energy=(u.square()*c+v.square()*e)*.5+d*u*v
        alpha=a[:,:,None,None]*torch.exp(-energy)
        alpha=alpha*((alpha>=1./255.)&(energy<=5.55))
        def layer(value):
            T=torch.cat([torch.ones_like(value[:,:1]),(1.-value).cumprod(1)],1)
            mass=1.-T[:,-1]
            return mass,(value*T[:,:-1]*z[:,:,None,None]).sum(1)/mass.clamp_min(1.e-7)
        first=z[:,:,None,None]<cut[:,None]
        _,f=layer(alpha*first)
        back,r=layer(alpha*(~first))
        ref=-torch.log1p(-alpha*first).sum(1)
        for x,y in ((tau,ref),(F,f),(B,back),(R,r)):
            torch.testing.assert_close(x,y,atol=3.e-5,rtol=3.e-5)
        zref,aref=combined(tau,F,B,R)
        full,depth=layer(alpha)
        torch.testing.assert_close(zref,depth,atol=4.e-5,rtol=4.e-5)
        torch.testing.assert_close(aref,full)
        slope=torch.randn_like(tau)
        for x,y in zip(torch.autograd.grad((tau*slope).sum(),(uv,co,a)),
                       torch.autograd.grad((ref*slope).sum(),(uv,co,a))):
            torch.testing.assert_close(x,y,atol=8.e-6,rtol=2.e-5)


if __name__=="__main__":
    unittest.main()
