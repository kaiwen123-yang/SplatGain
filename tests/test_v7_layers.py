"""Independent reference reductions for small, fixed-visibility rays."""
import unittest
import torch
from splatgain.v7_layers import Score


def reference(mu,co,z,op,rgb,d,c,w,coupling,sharp):
    x,y=(mu-.5).unbind(-1)
    weight=op*torch.exp(-.5*(co[...,0]*x*x+co[...,2]*y*y)-co[...,1]*x*y)
    trans=torch.cumprod(1.-weight,dim=1)
    mass=weight*torch.cat([torch.ones_like(trans[:,:1]),trans[:,:-1]],1)
    D=d.reshape(-1,1)
    col=c.reshape(-1,1,3)
    tau=(.012+.004*D.square()).clamp_max(.065)
    radiance=1/(1+(rgb[None]-col).square().sum(2)/.03)
    density=1/(1+((z-D)/tau).square())
    hit=torch.where((D>=.3)&(D<=8),density*(1-coupling+coupling*radiance),radiance)
    norm=mass/mass.sum(1,keepdim=True)
    mean=(norm*z).sum(1,keepdim=True)
    variance=(norm*(z-mean).square()).sum(1)
    loss=-torch.log(.08+(mass*hit).sum(1))+sharp*variance/(.0064+variance)
    return (loss*w.ravel()).sum()


@unittest.skipUnless(torch.cuda.is_available(),"needs CUDA")
class Layers(unittest.TestCase):
    def test_fixed_rays(self):
        for beta,penalty in [(0.,0.),(.65,.9),(1.,.2)]:
            g=torch.Generator().manual_seed(315)
            t=lambda *sz:torch.rand(*sz,generator=g).cuda()
            uv=t(4,5,2)
            co=t(4,5,3)
            co[...,0]+=1
            co[...,2]+=1
            co[...,1]-=.5
            z=(t(4,5)*.42+1.8).sort(1).values
            a=t(4,5)*.45+.22
            rgb=t(5,3)
            vals=[x.requires_grad_()for x in (uv,co,z,a,rgb)]
            d=z.detach()[:,2:3,None].clone()+.008
            d[0]=0.
            c=t(4,1,1,3)
            w=t(4,1,1)
            ids=torch.arange(20,dtype=torch.int32,device=z.device)
            f=Score.apply(*vals,d,c,w,ids[0::5],ids,16,beta,penalty)
            grad=torch.autograd.grad(f,vals)
            data=[x.detach().double().requires_grad_() for x in vals]
            r=reference(*data,d.double(),c.double(),w.double(),beta,penalty)
            expected=torch.autograd.grad(r,data)
            torch.testing.assert_close(f,r.float(),atol=2.e-5,rtol=5.e-5)
            for x,y in zip(grad,expected,strict=True):
                torch.testing.assert_close(x,y.float(),atol=2.e-4,rtol=3.e-4)
