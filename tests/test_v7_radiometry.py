"""Finite differences for the projected colour derivative at fixed correspondences."""
import unittest
import torch
from splatgain.v7_radiometry import samples


class Radiometry(unittest.TestCase):
    def test_measured_motion_and_axial_derivative(self):
        dtype=torch.double
        y,x=torch.meshgrid(torch.arange(34),torch.arange(46),indexing="ij")
        pattern=torch.stack([x*3+y,x+y*3,2*x+y],-1).byte()
        image=torch.stack([pattern,pattern.roll(1,1)])
        ref=torch.full((2,34,46),2.,dtype=dtype)
        sites=torch.tensor([13*46+20,19*46+16])
        k=[55.,56.,22.,17.]
        f=torch.tensor([0,0]);other=torch.tensor([[1],[1]])
        base=torch.eye(4,dtype=dtype).repeat(2,1,1)
        base[1,:3,3]=torch.tensor([.014,.021,.0])
        D=torch.tensor([[1.355,1.42,1.61,1.02],[1.16,1.45,1.49,1.11]],dtype=dtype)
        def probe(T=base,z=D):
            return samples(image,ref,k,T,f,sites,z,other)
        features,J,A,r=probe()
        self.assertEqual(features.shape,(2,1,4,16))
        def linear(twist):
            q=base.clone()
            q[0,:3,3]+=twist[:3]*.02
            ax,ay,az=twist[3:]*.01
            q[0,:3,:3]=torch.matrix_exp(torch.tensor([[0.,-az,ay],[az,0.,-ax],[-ay,ax,0.]],dtype=dtype))
            return probe(T=q)[-1]
        for i in range(6):
            p=torch.eye(6,dtype=dtype)[i]*.001
            diff=(linear(p)-linear(-p))/.002
            torch.testing.assert_close(diff,-J[...,i],atol=3.e-7,rtol=1.e-5)
        shift=(probe(z=D+.00002)[-1]-probe(z=D-.00002)[-1])/.002
        torch.testing.assert_close(shift,-A,atol=3.e-7,rtol=1.e-5)
        ref[1]=.55
        hidden=probe()
        self.assertFalse(hidden[1].any()or hidden[2].any()or hidden[3].any())


if __name__=="__main__":
    unittest.main()
