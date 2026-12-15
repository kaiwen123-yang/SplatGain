import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.real.render import Renderer


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux/WSL reference backend")
class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = TemporaryDirectory()
        cls.addClassCleanup(cls.cache.cleanup)
        cls.cpu = Renderer(build_dir=cls.cache.name)
        cls.K = np.array([[72., 0, 14], [0, 70., 12], [0, 0, 1]])
        cls.cam = np.eye(4)
        cls.size = (24, 32)
        cls.pts = np.array([[0., 0., 2., .06, 0., .7, .5, .7],
                            [0., 0., 1., .03, .9, .2, .3, .3]])

    def test_empty(self):
        img, _ = self.cpu(np.empty((0, 8)), self.K, self.cam, self.size)
        self.assertTrue(np.all(img[:, :, :4] == 0))
        self.assertTrue(np.isposinf(img[:, :, 4]).all())

    def test_depth_order_and_color(self):
        img, _ = self.cpu(self.pts, self.K, self.cam, self.size)
        np.testing.assert_allclose(img[12, 14], [.27, .403, .335, .79, 2.], atol=1e-6)
        pts = self.pts.copy()
        pts[1, 7] = .6
        self.assertEqual(self.cpu(pts, self.K, self.cam, self.size)[0][12, 14, 4], 1.)

    def test_finite_difference(self):
        rgb = np.full((*self.size, 3), .2)
        pts = self.pts.copy()
        pts[:, 4] += .04
        _, grad = self.cpu(pts, self.K, self.cam, self.size, rgb)
        def loss(x):
            y = self.cpu(x, self.K, self.cam, self.size)[0][..., :3]
            return ((y - rgb)**2).sum() / 2
        for i, j in np.ndindex(grad.shape):
            change = np.zeros_like(pts)
            change[i, 4+j] = .001
            fd = (loss(pts + change) - loss(pts - change)) / .002
            np.testing.assert_allclose(fd, grad[i, j], rtol=3e-4, atol=2e-4)

    @unittest.skipUnless(os.environ.get("SPLATGAIN_CUDA_TEST") == "1", "Opt-in CUDA")
    def test_cuda_agreement(self):
        gpu = Renderer("cuda", build_dir=self.cache.name)
        x = self.cpu(self.pts, self.K, self.cam, self.size)[0]
        y = gpu(self.pts, self.K, self.cam, self.size)[0]
        np.testing.assert_allclose(x, y, atol=2e-6)
        np.testing.assert_array_equal(y, gpu(self.pts, self.K, self.cam, self.size)[0])
