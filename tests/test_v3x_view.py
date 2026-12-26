import unittest
import numpy as np
from splatgain.v3x_view import camera


class ViewTest(unittest.TestCase):
    def test_sign_and_sample_centres(self):
        T,K = np.eye(4),np.eye(3)
        T[:3,3] = (1.,-2.,.5)
        V,k = camera(T,K,64,48)
        np.testing.assert_allclose(V@T,np.eye(4))
        np.testing.assert_allclose(k[:2,2],[.5,.5])
        np.testing.assert_array_equal(K,np.eye(3))

    def test_reject_mirrors_and_intrinsics(self):
        for mirror in (-1.,1.8,np.nan):
            T = np.eye(4)
            T[0,0] = mirror
            with self.assertRaises(ValueError):
                camera(T,np.eye(3),1,1)
        for k in [np.eye(2),np.zeros((3,3)),np.diag([-1.,1.,1.])]:
            with self.assertRaises(ValueError):
                camera(np.eye(4),k,1,1)
        with self.assertRaises(ValueError):
            camera(np.eye(4),np.eye(3),-1,2)
