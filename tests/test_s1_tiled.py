"""Independent finite differences and visibility tests for the tiled backend."""
import os
from pathlib import Path
import shutil
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from splatgain.tiled import Tiled


def rotation(j,h):
    R = np.eye(3)
    i,k = (j+1)%3, (j+2)%3
    R[i,i] = R[k,k] = np.cos(h)
    R[i,k], R[k,i] = -np.sin(h), np.sin(h)
    return R


@unittest.skipUnless(sys.platform=="linux" and shutil.which("g++"), "needs the Linux C++ backend")
class TiledChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = Tiled("cpu")

    def setUp(self):
        self.field = dict(ids=np.array([12,4],np.int64), center=np.array([[.01,.03,2.],[.07,-.03,2.2]]),
                          orientation=np.stack((rotation(1,.5),rotation(0,-.3))),
                          log_scale=np.log([[.2,.12,.05],[.11,.16,.06]]),
                          opacity_logit=np.array([1.4,1.1]), rgb=np.array([[.3,.2,.4],[.9,.1,.3]]))
        self.K = np.array([[11.,0,8.],[0,13.,5.],[0,0,1.]])
        self.T = np.eye(4)
        self.T[:3,:3] = rotation(1,.05)
        self.T[:3,3] = [-.01,.01,.01]
        self.size = (11,17)
        self.up = np.random.default_rng(4107).standard_normal((*self.size,5))

    def test_gradient_full_parameterization(self):
        _, g, _ = self.backend(self.field,self.K,self.T,self.size,self.up)
        def scalar(key,idx,h):
            f = {k:v.copy() for k,v in self.field.items()}
            T = self.T
            if key=="pose":
                step = np.eye(4)
                if idx[0]<3:
                    step[idx[0],3] = h
                else:
                    step[:3,:3] = rotation(idx[0]-3,h)
                T = self.T @ np.linalg.inv(step)
            elif key=="rotation":
                i,j = idx
                f["orientation"][i] = rotation(j,h) @ f["orientation"][i]
            else:
                f[key][idx] += h
            image, _, _ = self.backend(f,self.K,T,self.size)
            return np.sum(image[...,:5]*self.up)
        h = 1.e-6
        for key, a in g.items():
            exact = np.zeros_like(a)
            for idx in np.ndindex(a.shape):
                exact[idx] = (scalar(key,idx,h)-scalar(key,idx,-h))/(2*h)
            np.testing.assert_allclose(a,exact,atol=1.e-7,rtol=1.e-6,err_msg=key)

    def test_ties_by_id_and_clipping(self):
        f = self.field
        f["center"][:] = [0.,0.,2.]
        f["opacity_logit"][:] = 0.
        image, _, _ = self.backend(f,self.K,np.eye(4),self.size)
        expected = .5*f["rgb"][1]+.25*f["rgb"][0]+.25*.05
        np.testing.assert_allclose(image[5,8,:3],expected)
        np.testing.assert_allclose(image[5,8,3:],[1.5,.75,2.])
        f["center"][:,2] = [-1.,.05]
        image, grads, _ = self.backend(f,self.K,np.eye(4),self.size,self.up)
        np.testing.assert_allclose(image[...,:3],.05)
        np.testing.assert_allclose(image[...,3:],0.)
        for value in grads.values():
            np.testing.assert_array_equal(value,0.)

    def test_partial_tiles_and_offscreen_centres(self):
        f = self.field
        f["center"][0] = [-1.5,0.,2.]
        f["center"][1,2] = 0.
        a, _, _ = self.backend(f,self.K,np.eye(4),self.size)
        self.assertGreater(a[5,0,4], .4)
        self.assertEqual(a[-1,-1,4], 0.)
        with self.assertRaises(ValueError):
            self.backend(f,self.K,np.eye(4),self.size,np.zeros((*self.size,6)))

    @unittest.skipUnless(os.getenv("SPLATGAIN_TILED_CUDA")=="1", "opt in to the CUDA test")
    def test_cuda_forward_and_vjp(self):
        args = self.field,self.K,self.T,self.size,self.up
        a,g,_ = self.backend(*args)
        b,h,s = Tiled("cuda")(*args)
        self.assertGreater(s["device_bytes"],0)
        np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-10)
        for k in g:
            np.testing.assert_allclose(g[k],h[k],rtol=0.,atol=1.e-9)


if __name__ == "__main__":
    unittest.main()
