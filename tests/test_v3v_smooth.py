import os
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

with patch.dict(os.environ, {k:os.getenv(k,".") for k in ("BASE","DATA")}):
    from experiments.v3v_smooth import regularize


class TestCorrection(unittest.TestCase):
    def test_pure_gauge(self):
        a = np.repeat(np.eye(4)[None], 6, 0)
        a[:,0,3] = np.arange(6)
        R = np.eye(4)
        R[:3,:3] = Rotation.from_rotvec([.04,-.2,.05]).as_matrix()
        R[:3,3] = [.1,.04,.06]
        np.testing.assert_allclose(regularize(a,R@a,np.arange(6)*8,4.,1), a, atol=1.e-12)

    def test_denoising(self):
        a = np.repeat(np.eye(4)[None], 17, 0)
        b = a.copy()
        b[1::2,1,3] = 1.
        c = regularize(a,b,np.arange(17)*8,4.,0)
        self.assertLess(abs(np.diff(c[:,1,3])).max(),.2)
        np.testing.assert_allclose(a[0],c[0])
        with self.assertRaises(ValueError):
            regularize(a,b,np.zeros(17),4.,0)
