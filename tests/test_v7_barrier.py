"""Enumerate all endpoint mixtures of the admitted edits in small scenes."""
import unittest
import numpy as np
import torch
from splatgain.v7_barrier import basis,replace_opacity,decode,constrain,interpolate


class Barrier(unittest.TestCase):
    def test_union_and_unchanged_geometry(self):
        g=np.zeros((3,14),dtype=np.float32)
        g[:,0]=np.arange(3)
        g[:,3]=1.
        g[:,7:10]=.01
        g[:,10]=.6
        q=np.vstack([g,g[:1]])
        q[0,7]=.02
        q[1,10]=76/255.
        q[-1,1]=.02
        payload,x,y,moved=basis(g,q)
        self.assertEqual(moved.tolist(),[True,False,False])
        self.assertEqual(x.tolist(),[153,153,153,0,0])
        self.assertEqual(y.tolist(),[0,76,153,153,153])
        first=decode(replace_opacity(payload,x));next_=decode(replace_opacity(payload,y))
        np.testing.assert_array_equal(first[:,:10],next_[:,:10])
        np.testing.assert_array_equal(first[:,11:],next_[:,11:])
        self.assertEqual((next_[:,10]>0).sum(),4)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA")
    def test_multiray_mixtures(self):
        rng=torch.Generator(device="cuda").manual_seed(106)
        rand=lambda *shape:torch.rand(*shape,generator=rng,device="cuda")
        for case in range(5):
            N=7
            uv=rand(2,N,2)*3.+.5
            conic=rand(2,N,3)*.2+uv.new_tensor([.85,-.10,.62])
            z=torch.linspace(.4,1.5,N,device="cuda")[None].repeat(2,1)
            meta=dict(means2d=uv,conics=conic,depths=z,tile_size=16,
                      flatten_ids=torch.arange(2*N,device="cuda",dtype=torch.int32),
                      isect_offsets=torch.tensor([0,N],device="cuda",dtype=torch.int32))
            y,x=torch.meshgrid(torch.arange(5,device="cuda"),torch.arange(7,device="cuda"),indexing="ij")
            dx,dy=(uv[:,None,None]-torch.stack([x,y],-1)[:,:,None]-.5).unbind(-1)
            a,b,c=conic[:,None,None].unbind(-1)
            power=(a*dx.square()+c*dy.square())*.5+b*dx*dy
            kernel=torch.exp(-power)*(power<=5.55)
            before=(rand(N)*180+60).byte()
            after=(rand(N)*240).byte()
            before[::3]=0
            after[1::3]=0
            def draw(op):
                alpha=kernel*op[:,None,None,None].float()/255.
                alpha=alpha.clamp_max(.999)*(alpha>=1/255.)
                trans=(1.-alpha).cumprod(-1)
                inp=torch.cat([torch.ones_like(trans[...,:1]),trans[...,:-1]],-1)
                A=1-trans[...,-1]
                d=(inp*alpha*z[:,None,None]).sum(-1)/A.clamp_min(1.e-8)
                return A,d
            A,Z=draw(before[None])
            anchor=(Z[0]+(rand(2,5,7)-.5)*.025).contiguous()
            viable=A[0]>=.5
            self.assertTrue(viable.any())
            for mode in ("coverage","ten","two"):
                limits=torch.full((N,),256,device="cuda",dtype=torch.int32)
                stats=limits.new_zeros(4)
                constrain(meta,before,after,anchor,limits,stats,mode)
                top=interpolate(before,after,limits)
                # Exhaust every vertex of the per-atom box, plus non-corner byte values.
                bits=(torch.arange(2**N,device="cuda")[:,None]>>torch.arange(N,device="cuda"))&1
                vertices=torch.where(bits.bool(),top[None],before[None])
                interior=interpolate(before,after,(rand(60,N)*limits).int())
                alpha,d=draw(torch.cat([vertices,interior]))
                self.assertGreaterEqual(float(alpha[:,viable].min()),.5-1.e-6)
                if mode!="coverage":
                    tolerance=.1 if mode=="ten"else .02
                    self.assertLessEqual(float((d-anchor).abs()[:,viable].max()),tolerance+1.e-6)
                self.assertTrue((limits<256).any())

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA")
    def test_two_safe_edits_together_lose_coverage(self):
        # Two 90/255 to 64/255 edits. Either one covers over half; together they leave a hole.
        x=torch.tensor([90,90],device="cuda",dtype=torch.uint8)
        y=torch.tensor([64,64],device="cuda",dtype=torch.uint8)
        meta=dict(means2d=torch.full((1,2,2),.5,device="cuda"),conics=torch.ones(1,2,3,device="cuda"),
            depths=torch.ones(1,2,device="cuda"),tile_size=16,
            flatten_ids=torch.arange(2,device="cuda",dtype=torch.int32),isect_offsets=torch.zeros(1,device="cuda",dtype=torch.int32))
        m=torch.full((2,),256,device="cuda",dtype=torch.int32)
        c=m.new_zeros(4)
        constrain(meta,x,y,torch.ones((1,1,1),device="cuda"),m,c,"coverage")
        projected=interpolate(x,y,m)
        self.assertEqual(projected.tolist(),[75,75])
        self.assertGreater(float(1.-(1.-projected.float()/255).prod()),.5)
        self.assertLess(float(1.-(1.-(projected.float()-1)/255).prod()),.5)


if __name__=="__main__":
    unittest.main()
