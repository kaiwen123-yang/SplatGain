import numpy as np
import unittest
from splatgain.v3w_direct import pyramid, align, stats


class TestDenseOdometry(unittest.TestCase):
    def test_plane(self):
        k = np.array([[525.,0,319.5],[0,525.,239.5],[0,0,1.]])
        z = np.full((480,640),2.,"f")
        rgb = np.ones((480,640,3),"f")*.2
        a = pyramid(rgb,z,k)
        b = pyramid(rgb,z-.025,k)
        for x in a:
            self.assertFalse(set(zip(*x.cells)) & set(zip(*x.tests)))
        T,r = align(a,b,np.eye(4))
        self.assertEqual(r["status"],"accepted")
        # Tangential motion of a constant plane is unobservable.
        self.assertLess(r["min_ratio"],1.e-9)
        self.assertAlmostEqual(T[2,3],-.025,places=4)
        self.assertLess(abs(T[0,3])+abs(T[1,3]),1.e-5)
        self.assertLess(np.linalg.norm(T[:3,:3]-np.eye(3)),1.e-4)

    def test_no_depth(self):
        k = np.eye(3)
        depth = np.zeros((480,640),"f")
        p = pyramid(np.zeros((480,640,3),"f"),depth,k)
        T,meta = align(p,p,np.eye(4))
        self.assertIsNone(T)
        self.assertEqual(meta["status"],"insufficient")
