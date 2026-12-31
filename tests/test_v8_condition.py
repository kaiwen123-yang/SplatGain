import unittest
import numpy as np
import torch
from splatgain.v8_condition import selected,statistics,reduce_grid


class ProtectedPackets(unittest.TestCase):
    def test_stride_and_origin(self):
        c=np.zeros((12,480,640,3),dtype="u1")
        d=np.zeros(c.shape[:3],dtype="<u2")
        d[:,1::4,1::4]=5000
        c[:,1::4,1::4]=127
        a,b,k=reduce_grid(c,d,(525.,525.,319.5,239.5))
        self.assertEqual(k,(131.25,131.25,79.625,59.625))
        self.assertEqual(a.shape,(12,120,160,3))
        self.assertTrue(np.all(a==127) and np.all(b==5000))
        b[0,0,:5]=[1499,1500,40000,40001,0]
        _,z,rgb,labels=selected(np.tile(np.eye(4),(12,1,1)),a,b,np.arange(12),"cpu")
        self.assertEqual(z[0,0,:5].tolist(),[0,300,8000,0,0])
        self.assertEqual(rgb.dtype,torch.uint8)
        self.assertEqual(labels.tolist(),[0]*6+[1]*6)

    def test_free_space_and_censoring(self):
        e=torch.zeros(4,16)
        e[0,2]=35
        e[1,1]=e[2,1]=10
        e[2,3]=10
        e[3,0]=10
        r=statistics(e)
        self.assertEqual(r[0].sum().item(),0.)
        self.assertGreater(r[2,1].item(),r[1,1].item())
        self.assertAlmostEqual(r[3,0].item(),10/11,places=6)
        self.assertEqual(r[3,1].item(),0.)


if __name__=="__main__":
    unittest.main()
