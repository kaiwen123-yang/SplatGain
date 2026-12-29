"""Check discrete attenuation with shared rays at and below the sampling cutoff."""
import unittest
import torch
from splatgain.v7_gap_cap import append


@unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
class SharedBudget(unittest.TestCase):
    def test_quantized(self):
        torch.manual_seed(4817)
        b,n,old=8,113,7
        device="cuda"
        start=torch.arange(b,device=device,dtype=torch.int)[:,None,None]*n
        peak=torch.randint(0,256,(n,),device=device,dtype=torch.uint8)
        peak[7]=255
        mu=torch.randn(b,n,2,device=device)+.5
        mu[:,7]=.5
        conic=mu.new_tensor([1.,0.,1.]).expand(b,n,3).contiguous()
        z=torch.linspace(.3,3.,n,device=device).expand(b,n).contiguous()
        meta=dict(isect_offsets=start,flatten_ids=torch.arange(b*n,device=device,dtype=torch.int),
                  means2d=mu,conics=conic,depths=z,tile_size=1)
        q=mu.new_tensor([1.42,.045,1.4,.2,0.]).repeat(b,1,1,1)
        q[0,0,0,1]=-1.
        limits=peak.int().repeat(4,1)
        counters=limits.new_zeros(4)
        append(meta,old,peak,q,limits,counters)
        self.assertTrue((limits[:,:old]==peak[:old]).all())
        self.assertTrue((limits[:,z[0]>1.42]==peak[z[0]>1.42]).all())
        mass=(-.5*(mu-.5).square().sum(-1)).exp()[None]*limits[:,None].float()/255.
        active=(z<1.42)&(torch.arange(n,device=device)>=old)[None]
        tau=(-torch.log1p(-mass.clamp_max(.999))*(mass>=1./255.)*active[None]).sum(-1)
        req=q[:,0,0,1:].T
        self.assertTrue((tau[req>=0.]<=req[req>=0.]+.00001).all())
        self.assertEqual(counters.tolist(),[b-1,b,b,b])
        self.assertTrue((limits[1]>=limits[2]).all())

    def test_no_change(self):
        a=torch.tensor([215,193],device="cuda",dtype=torch.uint8)
        mu=torch.full((1,2,2),.5,device=a.device)
        meta=dict(isect_offsets=a.new_zeros(1,1,1,dtype=torch.int),flatten_ids=a.new_tensor([0,1],dtype=torch.int),
             means2d=mu,conics=mu.new_tensor([[[1.,0.,1.],[1.,0.,1.]]]),depths=mu.new_tensor([[1.,3.]]),tile_size=1)
        v=mu.new_tensor([1.5,0.,0.,0.,0.]).view(1,1,1,5)
        lim=a.int().repeat(4,1)
        count=lim.new_zeros(4)
        append(meta,1,a,v,lim,count)
        self.assertTrue((lim==a).all())
        self.assertEqual(count.sum().item(),0)


if __name__=="__main__":
    unittest.main()
