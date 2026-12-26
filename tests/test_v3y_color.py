import unittest
import torch
from splatgain.v3y_color import fuse


class TestAppearance(unittest.TestCase):
    def test_non_geometric_cannot_vote(self):
        layers = torch.zeros(9,3,2,6)
        layers[:,:,0,:3] = .9
        layers[:,:,0,3] = 1.
        layers[:2,:,0,4] = 1.5
        layers[:2,:,0,5] = 1.
        fallback = torch.zeros(3,2)
        bg = torch.full((3,2,3),.5)
        c,z = fuse(layers,torch.zeros(9),fallback,bg)
        torch.testing.assert_close(z[:,0],torch.full((3,),1.5))
        torch.testing.assert_close(z[:,1],torch.zeros(3))
        torch.testing.assert_close(c[:,1],bg[:,1])
        torch.testing.assert_close(c[:,0],torch.full((3,3),.9))
        layers[:,:,:,4] = 1.7
        layers[:,:,:,5] = 0.
        c,z = fuse(layers,torch.zeros(9),fallback,bg)
        torch.testing.assert_close(z,fallback)

    def test_pose_scale_and_bounds(self):
        layers = torch.ones(9,1,1,6)
        layers[2:,:,:,:3] = .9
        layers[:2,:,:,:3] = .1
        layers[2:,:,:,4] = 3.
        cost = torch.tensor([0.,0.,10.,10.,10.,10.,10.,10.,10.])
        c,z = fuse(layers,cost,torch.zeros(1,1),torch.zeros(1,1,3))
        torch.testing.assert_close(z,torch.ones(1,1))
        torch.testing.assert_close(c,torch.full((1,1,3),.1))
        with self.assertRaises(ValueError):
            fuse(layers[:3],cost,torch.zeros(1,1),torch.zeros(1,1,3))
