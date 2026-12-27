import unittest
import numpy as np
import os
from unittest.mock import patch
from pathlib import Path

with patch.dict(os.environ,BASE=os.environ.get("BASE",str(Path.cwd()))):
    from experiments.eth_data import sampled,references,sfm_references,Video


class TestCalibration(unittest.TestCase):
    def test_native_crop_and_calibration(self):
        K = np.array([[726.2874,0.,354.6497],[0.,726.2874,186.4657],[0.,0.,1.]])
        k,(y,x) = sampled(K,(458,739))
        self.assertEqual((len(y),x.shape[1]),(120,160))
        u = (np.arange(160)-k[0,2])/k[0,0]
        v = (np.arange(120)-k[1,2])/k[1,1]
        self.assertLessEqual(np.abs(K[0,0]*u+K[0,2]-x[0]).max(),.500001)
        self.assertLessEqual(np.abs(K[1,1]*v+K[1,2]-y[:,0]).max(),.500001)

    def test_do_not_interpolate_gaps_or_extrapolate(self):
        t = np.array([0.,.01,.30,.31])
        q = np.zeros((4,8))
        q[:,0] = t
        q[:,1] = t
        q[:,7] = 1.
        z = references(q,np.array([-.1,0.,.002,.01,.15,.30,.308,.33]))
        self.assertEqual(set(z),{1,2,3,5,6})
        self.assertAlmostEqual(z[2][0,3],.002)
        np.testing.assert_allclose(z[6][:3,:3],np.eye(3))
        with self.assertRaises(ValueError):
            references(q[::-1],t)

    def test_sfm_rounded_per_image_records(self):
        t = 1540000000.+np.arange(5)*.0737
        data = np.zeros((4, 8))
        data[:, 7] = 1.
        data[:, 1] = [1., 2., 3., 4.]
        data[:, 0] = t[[0, 1, 3, 4]]+np.array([.00004, -.00004, .000049, -.000021])
        seen = sfm_references(data, t)
        self.assertEqual(set(seen), {0, 1, 3, 4})
        self.assertEqual(seen[3][0, 3], 3.)
        self.assertEqual(len(references(data, t)), 0)
        broken = data.copy()
        broken[1, 0] += .001
        with self.assertRaises(ValueError):
            sfm_references(broken, t)
        with self.assertRaises(ValueError):
            sfm_references(data, np.sort(np.r_[t, data[1, 0]]))
        broken[1, 0] = data[0, 0]+.000001
        with self.assertRaises(ValueError):
            sfm_references(broken, t)

    def test_write_reader_rejects_held(self):
        x = object.__new__(Video)
        x.schedule = [None]*8
        x.writes = [0]
        with self.assertRaises(ValueError):
            x.read(4)
        with self.assertRaises(ValueError):
            x.read(2,held=True)
        with self.assertRaises(ValueError):
            x.mapping([0,4])
