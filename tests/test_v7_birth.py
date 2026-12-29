"""Compare per-atom CUDA statistics with explicit compositing at a fixed basis."""
import unittest
import torch
from splatgain.v7_birth import accumulate,step


@unittest.skipUnless(torch.cuda.is_available(),"CUDA")
class Birth(unittest.TestCase):
    def test_heldout_and_full_derivative(self):
        B,H,W,N=3,3,4,6
        rng=torch.Generator(device="cuda").manual_seed(714)
        rand=lambda *s:torch.rand(*s,device="cuda",generator=rng)
        field=rand(N,14)
        levels=torch.linspace(.3,1.3,N,device="cuda")
        order=torch.tensor([0,4,1,2,5,3],device="cuda")
        pos=order.argsort()
        depth=levels[pos][None].expand(B,-1)
        uv=rand(B,N,2)*.6+1.
        co=rand(B,N,3)*.2+field.new_tensor([.6,-.15,.62])
        ids=order[None]+torch.arange(B,device="cuda")[:,None]*N
        meta=dict(tile_size=16,isect_offsets=torch.arange(B,dtype=torch.int32,device="cuda")*N,
                 flatten_ids=ids.flatten().int(),means2d=uv,conics=co,depths=depth)
        op=(.15+rand(N)*.6).contiguous()
        c=(rand(B,H,W,3)*255.).byte()
        d=rand(B,H,W)+.30
        owner=torch.tensor([0,1],device="cuda",dtype=torch.int32)
        record=rand(2,12)*0.
        accumulate(meta,field,op,owner,c,d,d,d,d*0.,0,record)
        y,x=torch.meshgrid(torch.arange(H,device="cuda"),torch.arange(W,device="cuda"),indexing="ij")
        rx,ry=(uv[:,None,None]-torch.stack([x,y],-1)[:,:,None]-.5).unbind(-1)
        a,b,e=co[:,None,None].unbind(-1)
        kernel=torch.exp(-.5*(rx.square()*a+ry.square()*e)-b*rx*ry)
        def render(param):
            alpha=(kernel*param)[:,:,:,order]
            T=torch.cumprod(1.-alpha,-1)
            mass=alpha*torch.cat([torch.ones_like(T[...,:1]),T[...,:-1]],-1)
            image=mass@field[order,11:]+.05*T[...,-1:]
            signed=(mass*(levels-d[...,None])).sum(-1)
            return image,signed
        image,err=render(op)
        for j in range(2):
            other=op.clone()
            other[j+4]+=.35
            after,left=render(other)
            change=(after-image)/.35
            shadow=(left-err)/.35
            weight=(torch.arange(B,device="cuda")!=owner[j])[:,None,None].float()
            robust=1./(1.+100.*err.square())
            vals=torch.stack([(weight*(change*(c.float()/255-image)).mean(-1)).sum(),
                       (weight*change.square().mean(-1)).sum(),
                       (-weight*robust*shadow*err).sum(),(weight*robust*shadow.square()).sum()])
            torch.testing.assert_close(record[j,[0,1,4,5]],vals,atol=1.e-5,rtol=5.e-5)
        self.assertTrue(torch.isfinite(step(op[4:],record)).all())


if __name__=="__main__":
    unittest.main()
