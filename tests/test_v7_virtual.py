import unittest
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from splatgain.v7_virtual import intermediate,proposals,project


class Virtual(unittest.TestCase):
    def test_interpolate(self):
        t=np.tile(np.eye(4),(3,1,1))
        t[:,0,3]=[0.,.04,.16]
        t[:,:3,:3]=Rotation.from_euler("x",[0.,.4,.6]).as_matrix()
        q=intermediate(t)
        np.testing.assert_allclose(q[:,0,3],[.02,.1])
        np.testing.assert_allclose(Rotation.from_matrix(q[:,:3,:3]).as_rotvec()[:,0],[.2,.5])
        np.testing.assert_allclose(intermediate(t,0.),t[:-1],atol=1.e-12)
        np.testing.assert_allclose(intermediate(t,1.),t[1:],atol=1.e-12)

    def test_ridges_no_wrap(self):
        q=torch.zeros(1,12,17,16)
        q[...,2]=2.
        q[...,3]=4.
        q[:,5,3,2]=.8
        q[:,3,0,2]=.9
        i,x,depth,w=proposals(q,"double",3,100)
        self.assertEqual(len(x),3)
        self.assertTrue(torch.equal(i,torch.zeros_like(i)))
        self.assertTrue((depth[:,[0,2]]>depth[:,1:2]+.10).all())
        self.assertTrue((x[:,0]>=0).all())
        for k in x.tolist():
            if k[1]-k[0]==3:
                self.assertEqual(k[0]//17,k[2]//17)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
    def test_one_depth_per_camera(self):
        d=torch.full((5,11,15),2.,device="cuda")
        d[0]=1.
        d[3]=1.003
        rgb=torch.full((*d.shape,3),128,device=d.device,dtype=torch.uint8)
        T=torch.eye(4,device=d.device)[None].repeat(5,1,1)
        Q=T[0:1].contiguous()
        left=torch.tensor([2],device=d.device)
        K=[70.,70.,7.,5.]
        v=project(d,rgb,K,T,Q,left)
        expected=d.new_tensor([1.,5.,1.,2.,2.,2.,3.,0.,1.,1.,0.,0.,.003,128/255.,128/255.,128/255.])
        torch.testing.assert_close(v,expected.expand_as(v),atol=2.e-6,rtol=1.e-5)
        without=project(d,rgb,K,T,Q,left,omit=True)
        self.assertTrue((without[...,1]==4).all()and (without[...,4]==0).all())


if __name__=="__main__":
    unittest.main()
