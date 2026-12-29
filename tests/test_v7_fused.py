"""Small optical observations checked against independent tensor splatting and patch functions."""
import unittest
import numpy as np
import torch
from splatgain.v7_fused import layers,warps,texture,judge
from splatgain.v7_peel import warp,consensus,classify,pixels,cameras
from splatgain.v7_patch import witness


@unittest.skipUnless(torch.cuda.is_available(),"CUDA")
class Fused(unittest.TestCase):
    def test_mixed_visibility(self):
        for n in (6,15):
            rng=torch.Generator(device="cuda").manual_seed(n)
            h,w=33,48
            rgb=torch.randint(256,(n,h,w,3),device="cuda",dtype=torch.uint8,generator=rng)
            depth=(torch.randint(3,(n,h,w),device="cuda",generator=rng)*.5).float()
            T=torch.eye(4,device="cuda")[None].repeat(n,1,1)
            T[:,0,3]=torch.arange(n,device="cuda")*.025
            k=[40.,40.,23.5,16.]
            origins=cameras(T,14)
            rays=pixels(k,depth)
            matrix=warps(T,origins)
            where=origins.int().contiguous()
            guide=depth.new_full((n,h,w),.5)
            a=torch.ones_like(guide)
            values=layers(0,where,matrix,rays,depth,rgb,guide,depth.new_tensor(k))
            ref=[]
            for i in range(n):
                l,r=warp(rays,depth,rgb,k,T,origins,i,guide[i])
                f,g=consensus(l),consensus(r)
                for z,q in enumerate((f,g)):
                    row=torch.cat([q[0][:,None],q[1],q[2][:,None],q[3][:,None]],1)
                    torch.testing.assert_close(values[i,:,:,z].reshape(-1,6),row,rtol=1.e-5,atol=2.e-6)
                ref.append(classify(rgb[i],depth[i],guide[i],a[i],f,g))
            actual=judge(rgb,depth,guide,a,values)
            torch.testing.assert_close(actual,torch.stack(ref),rtol=2.e-5,atol=2.e-6)
            # Fast nearest-integer tie cases can differ; use integral offsets at both depth planes.
            T[:,0,3]=torch.arange(n,device="cuda")*.025
            origins=cameras(T,14)
            flags=witness(rgb.float()/255.,depth,k,T.cpu().numpy(),actual)
            other=texture(origins.int().contiguous(),T,rays,depth,rgb,actual,depth.new_tensor(k))
            torch.testing.assert_close(other,flags,rtol=2.e-5,atol=4.e-6)
            compact=texture(origins.int().contiguous(),T,rays,depth,rgb,actual.half(),depth.new_tensor(k))
            reference=texture(origins.int().contiguous(),T,rays,depth,rgb,actual.half().float(),depth.new_tensor(k))
            self.assertTrue(torch.equal(compact,reference.half()))


if __name__=="__main__":
    unittest.main()
