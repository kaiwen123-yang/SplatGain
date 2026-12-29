import unittest
import torch
import numpy as np
from scipy.spatial.transform import Rotation
from splatgain.v7_alignment_probe import rotation,apply,nearest,estimate,support,residual


class Alignment(unittest.TestCase):
    def setup_plane(self):
        torch.set_num_threads(1)
        T=torch.eye(4,dtype=torch.float64)[None].repeat(8,1,1)
        k=[100.,100.,79.5,59.5]
        y,x=torch.meshgrid(torch.arange(12,108,3),torch.arange(13,145,4),indexing="ij")
        points=torch.stack([(x.reshape(-1).double()-79.5)/50.,(y.reshape(-1).double()-59.5)/50.,
                            torch.full((x.numel(),),2.,dtype=torch.float64)],-1)[None]
        q=T[:1].clone()
        q[:,2,3]=.065
        depth=torch.full((8,120,160),2.,dtype=torch.float64)
        valid=points[...,2]>.3
        return q,T,points,k,depth,valid

    def test_rotation(self):
        torch.manual_seed(16)
        x=torch.randn(900,3,dtype=torch.float64)*3.
        x[0]=0.
        np.testing.assert_allclose(rotation(x).numpy(),Rotation.from_rotvec(x.numpy()).as_matrix(),atol=1.e-12)

    def test_plane_and_unidentifiable(self):
        q,T,p,k,d,valid=self.setup_plane()
        groups=torch.arange(8)%2
        matches=nearest(T,q,groups,1)
        self.assertTrue((groups[matches]==1).all())
        a=estimate(q,p,valid,T,k,d,matches)
        repaired=apply(q,a)
        self.assertLess(float(repaired[0,2,3].abs()),.0005)
        self.assertTrue((a[0,:2]==0.).all())
        before=support(q,p,valid,T,k,d,matches)
        after=support(repaired,p,valid,T,k,d,matches)
        self.assertGreater(after[0,1],before[0,1])
        self.assertTrue((estimate(q,p,valid,T,k,d*0,matches)==0.).all())

    def test_pose_sign(self):
        q,T,p,k,d,valid=self.setup_plane()
        groups=torch.arange(8)%2
        matches=nearest(T,q,groups,0)
        jac,b,w=residual(q,p,valid,T,k,d,matches)
        unit=torch.zeros(1,6,dtype=torch.float64)
        for j in range(6):
            shift=unit.clone()
            shift[:,j]=1.e-5
            _,a,_=residual(apply(q,shift),p,valid,T,k,d,matches)
            _,c,_=residual(apply(q,-shift),p,valid,T,k,d,matches)
            torch.testing.assert_close(jac[...,j],(c-a)/2.e-5,rtol=1.e-5,atol=1.e-6)


if __name__=="__main__":
    unittest.main()
