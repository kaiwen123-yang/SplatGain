"""A correct center is compatible with an overgrown front surface."""
import numpy as np
import unittest
from splatgain.v3be_ruler import POSTS,Z,measure


class PhysicalRuler(unittest.TestCase):
    def setUp(self):
        self.T=np.eye(4)
        self.x=(np.arange(640)-319.5)*Z/525.
        row=np.any([abs(self.x-center)<.5*w for center,w in POSTS],axis=0)
        self.label=np.broadcast_to(row,(480,640))
        self.truth=np.where(self.label,Z,3.5)

    def test_projection_and_truth(self):
        out=measure(self.T,self.truth,self.truth,self.label)
        for v in out:
            self.assertEqual(v["three"],81)
            self.assertAlmostEqual(v["true_raster_mm"],v["depth_matched_mm"])
            self.assertEqual(v["near_side_mm"],0.)
            self.assertLess(abs(v["true_raster_mm"]-v["width_mm"]),Z/525.*1000.)

    def test_thick_and_missing_do_not_pass(self):
        cases=[np.full_like(self.truth,Z),np.where(self.label,Z,0.)]
        for j,patch in enumerate(cases):
            rows=measure(self.T,patch,self.truth,self.label)
            for v in rows:
                self.assertEqual(v["three"],0)
                self.assertEqual(v["axis"],81)
                self.assertAlmostEqual(v["near_side_mm" if j==0 else "miss_side_mm"]+v["true_raster_mm"],120.)

    def test_invalid_reference_and_missing_window(self):
        with self.assertRaises(ValueError):
            measure(self.T,self.truth,self.truth,~self.label)
        self.T[0,3]=1.
        with self.assertRaises(ValueError):
            measure(self.T,self.truth,self.truth,self.label)
