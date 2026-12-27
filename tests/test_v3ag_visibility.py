import os
import subprocess
import unittest

import numpy as np


def tile_loss(x, mode):
    """Evaluate the loss from the complete ray, with no use of the CUDA derivatives."""
    y, u = np.mgrid[0:8, 0:8].astype("d")
    depth = np.where(u == 0, 0., np.where(u < 4, 2., 1.76))
    target = np.stack([55 + 13*u, 85 + 8*y, np.full_like(y, 105)], -1)/255.
    rgb = np.zeros_like(target)
    trans = np.ones_like(depth)
    f, h = np.zeros_like(depth), np.zeros_like(depth)
    radius = np.array([1.1, 1.8, 2.2, 1.6])*np.exp(x[:, 1])
    peak = np.array([.38, .59, .54, .77])*np.exp(x[:, 0])
    for i, z in enumerate([1.72, 1.985, 2.035, 2.4]):
        power = ((u - 2.2 - .62*i)**2 + (y - 3.4 + .25*i)**2)/(2*(radius[i]**2 + .09/16.))
        a = peak[i]*np.exp(-power)
        a[(power > 5.55) | (a < 1/255.)] = 0.
        assert (trans*(1.-a) >= .0001).all()
        rgb += (trans*a)[..., None] * np.array([.12+.2*i, .65-.14*i, .22+.06*i])
        trans *= 1.-a
        match = np.exp(-.5*((z-depth)/(.025+.008*depth**2))**2)
        h -= match*np.log1p(-a)
        f -= (1.-match)*(z < depth)*np.log1p(-a)
    rgb += .05*trans[..., None]
    color = 6.*np.square(rgb-target).sum()
    profile = (2*np.log1p(f/2.) - np.log1p(-.98*np.exp(-h)))[depth > 0].sum()
    return (color if mode != 1 else 0.) + (profile if mode != 0 else 0.)


class OpticalTests(unittest.TestCase):
    def test_zero_moment_does_not_imply_occupied(self):
        # Front absorption .4 and a .666.. conditional back both have weight .4.
        weights = np.array([.4, .6*(2./3.)])
        self.assertAlmostEqual(weights @ np.array([-.5, .5]), 0.)
        # The sensor sees a middle plane, 10 sigma from both absorbing layers.
        fraction = np.exp(-.5*10**2)
        front = -np.log(.6)*(1.-fraction)
        supported = -np.log(.2)*fraction
        self.assertGreater(front, .5)
        self.assertLess(supported, 1.e-18)

    def test_log_gradient(self):
        for mode in range(3):
            x = np.zeros((4, 2))
            for k in np.ndindex(x.shape):
                e = np.zeros_like(x)
                e[k] = 1.e-5
                large = (tile_loss(e, mode)-tile_loss(-e, mode))/(2*e[k])
                small = (tile_loss(e*.1, mode)-tile_loss(-e*.1, mode))/(.2*e[k])
                self.assertAlmostEqual(large, small, places=5)

    @unittest.skipUnless(os.getenv("SG_VIS_PROBE"), "CUDA gradient probe not built")
    def test_derivative_of_cuda_tile(self):
        data = np.loadtxt(subprocess.check_output([os.environ["SG_VIS_PROBE"]]).splitlines())
        self.assertEqual(data.shape, (12, 9))
        for a, i, dx, dy, h00, h01, h11, sx, sy in data:
            ref = []
            for j in (0, 1):
                e = np.zeros((4, 2))
                e[int(i), j] = 1.e-5
                ref.append((tile_loss(e, int(a))-tile_loss(-e, int(a)))/2.e-5)
            np.testing.assert_allclose([dx, dy], ref, rtol=2.e-5, atol=4.e-5)
            self.assertGreater(h00*h11-h01*h01, -1.e-5)
            self.assertLessEqual(sx*dx+sy*dy, 1.e-6)
            self.assertLessEqual(abs(sx), .65001)
            self.assertLessEqual(abs(sy), .25001)
        np.testing.assert_allclose(data[:4, 2:4]+data[4:8, 2:4], data[8:, 2:4], atol=5.e-5)
