"""Known parallax on a synthetic, textured plane and a textureless counterexample."""
import unittest
import torch
from splatgain.v7_stereo import neighbours,match,verify,tests


@unittest.skipUnless(torch.cuda.is_available(),"CUDA")
class Stereo(unittest.TestCase):
    def test_shifted_plane_and_missing_depth(self):
        n,H,W=9,65,91
        gen=torch.Generator(device="cuda").manual_seed(177)
        chart=torch.randint(0,256,(H,W+2*n,3),generator=gen,device="cuda",dtype=torch.uint8)
        rgb=torch.stack([chart[:,2*i:2*i+W]for i in range(n)])
        missing=torch.zeros(n,H,W,device="cuda")
        T=torch.eye(4,device="cuda")[None].repeat(n,1,1)
        T[:,0,3]=torch.arange(n,device="cuda")*.01
        near=neighbours(T)
        f,y,x=torch.meshgrid(torch.arange(n,device="cuda"),torch.arange(9,H-9,device="cuda"),
                             torch.arange(20,W-20,device="cuda"),indexing="ij")
        ids=((f*H+y)*W+x).flatten().int()
        k=[100.,100.,45.,32.]
        points=match(ids,near,rgb,missing,k,T)
        self.assertGreater(float(((points[:,0]-.5).abs()<.01).float().mean()),.98)
        votes=verify(ids,points,missing,k,T,near)
        decision=tests(torch.cat([points,votes],1))
        self.assertGreater(float(decision["unsupported"].float().mean()),.82)
        blank=match(ids,near,rgb*0,missing,k,T)
        self.assertFalse(tests(torch.cat([blank,votes],1))["unique"].any())


if __name__=="__main__":
    unittest.main()
