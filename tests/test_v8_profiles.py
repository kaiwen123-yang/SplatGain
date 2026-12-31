import unittest
import torch
from splatgain.v8_profiles import border, resolve, witnesses


class ProfileTests(unittest.TestCase):
    def test_one_pixel_line_and_missing_depth(self):
        z = torch.full((1,25,25), 2000, dtype=torch.int32)
        z[:,:,12] = 1000
        angle, rank, rear = border(z)
        self.assertEqual(int(rank[0,12,12]),5)
        self.assertEqual(int(angle[0,12,12]),0)
        self.assertTrue(bool(rear[0,12,15]))
        z[:,:,:] = 0
        self.assertFalse(border(z)[1].any())

    def test_keep_background_outside_footprint(self):
        z = torch.ones(1,25,25)
        c = torch.zeros(1,25,25,3)
        front = torch.zeros_like(z)
        front[:,:,12] = 1.
        fg = (front,c,front)
        bg = (z*2,c,z)
        p,_ = resolve((z,c,z),fg,bg,"near")
        self.assertEqual(float(p[0,12,12]),1.)
        self.assertEqual(float(p[0,12,15]),2.)
        self.assertEqual(float(p[0,12,16]),1.)
        f,_ = resolve((z,c,z),fg,bg,"front")
        self.assertTrue(torch.equal(f,z))

    def test_source_is_not_a_witness(self):
        camera = torch.eye(4).repeat(3,1,1)
        depth = torch.full((3,12,12),1000,dtype=torch.int32)
        depth[1] = 2000
        depth[2] = 500
        p = dict(xyz=torch.tensor([[0.,0.,1.]]), index=torch.tensor([0]))
        count = witnesses(camera,(10.,10.,5.,5.),depth,p)
        self.assertEqual(count.tolist(),[[0.,1.,2.]])
