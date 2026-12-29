import unittest
import torch
from splatgain.v7_stencil import footprint,polynomial,GRID
from splatgain.v7_direction import add


@unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
class Projector(unittest.TestCase):
    def test_sufficient_statistics(self):
        b,h,w,n=2,7,8,3
        f=torch.zeros(n,14,device="cuda")
        f[:,2]=f.new_tensor([1.,1.1,1.4])
        f[:,3]=1.
        f[:,7:10]=.02
        K=f.new_tensor([[30.,0.,4.],[0.,30.,3.],[0.,0.,1.]])
        V=torch.eye(4,device=f.device)[None].repeat(b,1,1)
        V[1,0,3]=.01
        means=f.new_tensor([[[4.2,3.7],[3.4,2.91],[5.3,4.1]],[[4.4,3.75],[5.1,2.3],[2.35,3.9]]])
        k=f.new_tensor([1.4,.08,1.5])[None,None,:].repeat(b,n,1)
        op=f.new_tensor([[.67,.64,.75],[.44,.73,.68]])
        z=f[:,2][None].repeat(b,1)
        meta=dict(isect_offsets=torch.tensor([0,3],device=f.device,dtype=torch.int32),
             flatten_ids=torch.arange(6,device=f.device,dtype=torch.int32),means2d=means,conics=k,opacities=op,
             depths=z,tile_size=8)
        projection=footprint(f,V,K,k)
        self.assertTrue((projection[...,2]>=0).all())
        idx=torch.arange(b*h*w,device=f.device).reshape(b,h,w)
        cut=f.new_full((b,h,w),1.2)
        votes=torch.where(idx%3==0,.70,torch.where(idx%3==1,-1.,0.))
        depth=torch.where(idx%2==1,1.,1.4)
        alpha=.50+.05*(idx%8).float()
        frac=.02*(1+idx%13).float()
        out=f.new_zeros(n,3,len(GRID),5)
        actual=add(meta,projection,cut,frac,votes,depth,alpha,out)
        # Standalone CPU per-pixel calculation, no GPU atom indexing.
        target=torch.zeros_like(actual,device="cpu",dtype=torch.float64)
        projection,means,op,z,depth,alpha,frac,votes=[t.double().cpu()for t in
                                        (projection,means,op,z,depth,alpha,frac,votes)]
        for t in range(b):
            for y in range(h):
                for x in range(w):
                    trans=1.
                    for j in range(n):
                        dx,dy=torch.tensor([x+.5,y+.5])-means[t,j]
                        e=.5*(1.4*dx**2+1.5*dy**2)+.08*dx*dy
                        a=op[t,j]*torch.exp(-e)
                        if e>5.55 or a<1./255.:
                            continue
                        A=alpha[t,y,x]
                        action=votes[t,y,x]
                        hit=(abs(depth[t,y,x]-z[t,j])<.05)
                        goal=0.
                        if action!=0 and z[t,j]<1.2:
                            weight=action if action>0 else -.55*action
                            if action>0:
                                y1=1.-torch.exp(frac[t,y,x]*torch.log1p(-a))
                                goal=a*weight*(1.5*torch.log(a/y1)).clamp(0.,7.)
                        else:
                            weight=.12*(.3+.7*trans)if hit else 0.
                        if 1.-(1.-A)/(1.-a)<.56:
                            weight=weight+.7*trans
                        x0=projection[t,j,:,:2]@torch.stack([dx,dy])
                        for p in range(5):
                            target[t,j,:,p]+=weight*a*x0**p
                        for p in range(3):
                            target[t,j,:,5+p]+=goal*x0**p
                        trans=trans*(1.-a)
        torch.testing.assert_close(actual.cpu().double(),target,rtol=1.e-4,atol=5.e-6)
        expected=polynomial(target,projection[...,2]).sum(0)
        torch.testing.assert_close(out.cpu().double(),expected,rtol=1.e-4,atol=.0002)


if __name__=="__main__":
    unittest.main()
