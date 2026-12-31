import unittest
import torch

from splatgain.v8_plane import dominant, grid, plane_field, image_signals


class SupportTests(unittest.TestCase):
    def test_measured_plane_only(self):
        t = torch.eye(4).repeat(6,1,1)
        t[:,0,3] = torch.linspace(-.025,.025,6)
        z = torch.full((6,128,160),2000,dtype=torch.int32)
        z[:,55:73,65:82] = 1700
        z[:,15:21,15:21] = 0
        c = torch.full((*z.shape,3),180,dtype=torch.uint8)
        c[:,55:73,65:82] = 20
        k = (150.,150.,79.5,63.5)
        o,b,r = dominant(t,k,z)
        self.assertGreater(r,.95)
        self.assertAlmostEqual(float(o[2]),2.,places=4)
        self.assertAlmostEqual(float(b[2,2]),-1.,places=4)
        st = grid(t,k,z,c,o,b,spacing=.025)
        self.assertFalse(st["domain"][:,15:21,15:21].any())
        self.assertTrue(st["domain"].any())
        self.assertTrue(torch.isfinite(image_signals(st,c)).all())
        g = plane_field(st,o,b,65536)
        self.assertEqual(int((g[:,10]>0).sum()),int(st["support"].sum()))
        self.assertTrue(torch.allclose(g[:,2],torch.full_like(g[:,2],2.),atol=1.e-5))
        self.assertTrue((g[:,7:10]>0).all())
