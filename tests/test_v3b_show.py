import unittest
import numpy as np

from experiments.v3b_show import evidence,rows
from experiments.v3b_show_sources import align


class ResultsFilm(unittest.TestCase):
    def test_no_scale_in_alignment(self):
        v=np.array([[1.,0.,0.],[2.,1.,0.],[0.,1.,1.],[0.,0.,1.]])
        ref=v[:,[2,0,1]]+np.array([1.,2.,3.])
        np.testing.assert_allclose(align(v,ref),ref,atol=1e-10)
        self.assertGreater(np.max(abs(align(v*2,ref)-ref)),.2)

    def test_registered_measurements(self):
        d=evidence()
        self.assertEqual(d['delivery'],[3,12])
        self.assertEqual(len(rows(d)),8)
        self.assertAlmostEqual(d['far'][1]-d['far'][2],48.29,places=2)
        self.assertAlmostEqual(d['speed'][0]/d['speed'][1],7.78,places=2)
        self.assertAlmostEqual((d['stats']['plain'][0]-d['stats']['geo'][0])*10,3.26,places=2)
