"""Optical attenuation identity, bounded least-squares global minimum, GPU per-ray moments."""
import unittest
import torch
from splatgain.v7_project import box,moments,apply


class Projection(unittest.TestCase):
    def test_exact_per_ray_before_fitting(self):
        rng=torch.Generator().manual_seed(984)
        a=torch.rand(64,80,generator=rng,dtype=torch.double)*.998
        rho=torch.rand(64,1,generator=rng,dtype=torch.double)
        target=-torch.expm1(rho*torch.log1p(-a))
        tau=-torch.log1p(-a).sum(1)
        torch.testing.assert_close(-torch.log1p(-target).sum(1),rho[:,0]*tau)
        self.assertTrue((target<=a).all())

    def test_box_satisfies_optimality_conditions(self):
        rng=torch.Generator().manual_seed(146)
        X=torch.randn(300,6,2,generator=rng,dtype=torch.double)
        H=X.transpose(1,2)@X+.01*torch.eye(2,dtype=X.dtype)
        C=torch.randn(300,2,generator=rng,dtype=X.dtype)*20.
        for high,shrink in ((7.,7.),(.001,7.),(7.,0.),(0.,7.)):
            x,y=box(H[:,0,0],H[:,0,1],H[:,1,1],C[:,0],C[:,1],high,shrink)
            pair=torch.stack([x,y],1)
            grad=(H@pair[...,None])[...,0]-C
            # Stationary iff projected gradient step leaves the point unchanged for this convex quadratic.
            updated=torch.minimum((pair-grad).clamp_min(0.),X.new_tensor([high,shrink]))
            torch.testing.assert_close(pair,updated,atol=1.e-10,rtol=1.e-10)
        g=X.new_ones(10,14)
        torch.testing.assert_close(apply(g,X.new_zeros(10,11)),g)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA")
    def test_moments(self):
        tau=torch.tensor([.8,.2,.5],device="cuda")
        b=3
        mu=torch.tensor([[[.8,.2],[.55,.4],[.6,.7]]],device="cuda").expand(b,-1,-1).contiguous()
        co=tau.new_tensor([1.,.1,2.]).expand(b,3,3)
        z=tau.new_tensor([1.,1.,2.]).expand(b,3)
        meta=dict(means2d=mu,conics=co,depths=z,opacities=tau.expand(b,3),
               isect_offsets=torch.tensor([0,3,6],dtype=torch.int32,device=tau.device),
               flatten_ids=torch.arange(9,dtype=torch.int32,device=tau.device),tile_size=16)
        out=tau.new_zeros(3,11)
        line=lambda vals:tau.new_tensor(vals).view(b,1,1)
        moments(meta,line([1.5,1.5,0]),line([.25,1.,0]),line([.7,-.85,0]),line([2.,2.,1.]),out)
        x,y=(mu[0]-.5).unbind(-1)
        e=.5*x*x+.1*x*y+y*y
        a=tau*torch.exp(-e)
        rate=(a/(-torch.expm1(.25*torch.log1p(-a)))).log()
        h=torch.stack([a,a*e,a*e.square()],1)
        ref=torch.cat([h*.7,h[:,:2]*.7*rate[:,None],h*.85,h],1)
        ref[-1,:8]=0
        ref[-1,8:]*=2
        torch.testing.assert_close(ref,out)


if __name__=="__main__":
    unittest.main()
