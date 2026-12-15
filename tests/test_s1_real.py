"""Small stand-ins for the fixed grid, B1 hit rule and masked gradient check."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.s1_real import grid, inspect_grid, project, samples, surface
from splatgain.real.render import Renderer


class RayGridTests(unittest.TestCase):
    def test_fixed_grid(self):
        mask = grid((120, 160))
        self.assertEqual(int(mask.sum()), 1200)
        self.assertTrue(mask[2, 2] and mask[118, 158])
        self.assertFalse(mask[0, 0] or mask[2, 3])

    def test_projection_ties_behind_camera_and_shift(self):
        points = np.array([[1., 0., z, .1, 1., 0., 0., .6]
                           for z in (2., 1., 1., -1.)], dtype="f")
        pose = np.eye(4)
        pose[0, 3] = 1.
        p = project(points, np.eye(3), pose)
        ids, z, alpha = samples(points, p, 0, 0)
        np.testing.assert_array_equal(ids, [1, 2, 0])
        np.testing.assert_array_equal(z, [1., 1., 2.])
        np.testing.assert_allclose(alpha, .6)
        self.assertFalse(len(samples(points, p, 10, 2)[0]))

    def test_surface_in_supplied_order(self):
        a, z = np.array([.5, .8]), np.array([1., 3.])
        self.assertEqual(surface(a, z), 1.)
        self.assertEqual(surface(a[::-1], z[::-1]), 3.)
        self.assertEqual(surface(np.array([]), np.array([])), np.inf)
        self.assertEqual(surface(np.array([.15, .25]), z), np.inf)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux CPU rasterizer")
    def test_masked_gradient_and_reverse_depth(self):
        # A single selected ray, off-grid RGB target differs from the rendering.
        view = SimpleNamespace(size=(4, 4), rgb=np.zeros((4, 4, 3), dtype="f"),
                               K=np.array([[4., 0., 2.], [0., 4., 2.], [0., 0., 1.]]),
                               pose=np.eye(4))
        points = np.array([[0., 0., 1., .4, .1, .1, .1, .6],
                           [0., 0., 2., .4, .9, .9, .9, .8]], dtype="f")
        with TemporaryDirectory() as tmp:
            _, row = inspect_grid(points, view, Renderer(build_dir=tmp))
        self.assertEqual(row["samples"], 2)
        self.assertEqual(row["reverse_depth_mismatches"], 1)
        self.assertEqual(row["sign_support"], 2)
        self.assertEqual(row["signed_suffix"]["wrong_sign"], 0)
        self.assertEqual(row["value_allocation_proxy"]["wrong_sign"], 1)


if __name__ == "__main__":
    unittest.main()
