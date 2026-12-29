"""Compare GPU derivatives with a dense reference, including saturated foreground stacks."""
import unittest
import torch
from splatgain.v7_absorb import optical_depth
from splatgain.v7_peel import pixels,warp,consensus


class Witness(unittest.TestCase):
    def test_no_self_votes_and_two_layers(self):
        k=[30.,30.,1.,1.]
        z=torch.stack([torch.full((3,3),v)for v in (1.,1.,2.,2.)])
        c=torch.zeros(4,3,3,3,dtype=torch.uint8)
        c[2:]=255
        T=torch.eye(4)[None].repeat(4,1,1)
        u=pixels(k,z)
        front,rear=warp(u,z,c,k,T,torch.tensor([[1,2,3]]),0,z[0])
        f,fc,_,fn=consensus(front)
        r,rc,_,rn=consensus(rear)
        self.assertTrue((f==1).all()and (fn==1).all())
        self.assertTrue((r==2).all()and (rn==2).all())
        self.assertTrue((fc==0).all()and (rc==1).all())

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA implementation")
    def test_dense_and_saturated(self):
        torch.manual_seed(526)
        B,N,H,W=2,48,4,5
        mu=torch.rand(B,N,2,device="cuda")*.2+1.70
        co=torch.rand(B,N,3,device="cuda")*.20+mu.new_tensor([.74,-.01,.91])
        op=torch.rand(B,N,device="cuda")*.2+.6
        z=torch.linspace(.35,2.,N,device="cuda")[None,:].expand(B,-1)
        weight=torch.rand(B,H,W,device="cuda")
        weight[0,0,0]=0.
        limit=torch.linspace(.37,1.87,H*W,device="cuda").view(1,H,W).expand(B,-1,-1)
        target=torch.tensor([.04,2.9],device="cuda")[:,None,None].expand(B,H,W)
        for x in (mu,co,op):
            x.requires_grad_()
        meta=dict(means2d=mu,conics=co,opacities=op,depths=z,
                flatten_ids=torch.arange(B*N,dtype=torch.int32,device="cuda"),
                tile_size=16,isect_offsets=torch.tensor([0,N],dtype=torch.int32,device="cuda"))
        loss=optical_depth(meta,limit,target,weight)
        dx=torch.autograd.grad(loss,(mu,co,op))
        y,x=torch.meshgrid(torch.arange(H,device="cuda"),torch.arange(W,device="cuda"),indexing="ij")
        diff=mu[:,:,None,None]-torch.stack([x,y],-1)-.5
        u,v=diff.unbind(-1)
        a,b,c=co[:,:,None,None].unbind(-1)
        energy=(a*u*u+c*v*v)*.5+b*u*v
        val=op[:,:,None,None]*torch.exp(-energy)
        active=(val>=1/255.)&(z[:,:,None,None]<limit[:,None])&(energy<=5.55)
        tau=-torch.log1p(-torch.where(active,val.clamp_max(.999),0.)).sum(1)
        self.assertGreater(float(tau.max().detach()),12.)
        change=torch.where(target<1.,tau-target,target-tau).relu()
        ref=((torch.sqrt(change.square()+.16)-.4)*weight).sum()
        grad=torch.autograd.grad(ref,(mu,co,op))
        torch.testing.assert_close(loss,ref)
        for lhs,rhs in zip(dx,grad):
            torch.testing.assert_close(lhs,rhs,rtol=3.e-5,atol=8.e-6)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA implementation")
    def test_buried_splat(self):
        f=torch.full((1,32),.75,device="cuda",requires_grad=True)
        meta=dict(means2d=f.new_full((1,32,2),.5),conics=f.new_ones(1,32,3),opacities=f,
                 depths=f.new_ones(f.shape),flatten_ids=torch.arange(32,dtype=torch.int32,device="cuda"),
                 tile_size=16,isect_offsets=torch.zeros(1,device="cuda",dtype=torch.int32))
        loss=optical_depth(meta,f.new_full((1,1,1),2.),f.new_full((1,1,1),.04),f.new_ones(1,1,1))
        loss.backward()
        self.assertGreater(float(f.grad.min()),3.9)
        self.assertLess(float((f.grad-f.grad.mean()).abs().max()),1.e-5)


if __name__=="__main__":
    unittest.main()
