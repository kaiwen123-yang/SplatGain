import unittest
import numpy as np
from splatgain.v3aj_interval import absorb_interval, widths, margin


class RayIntervals(unittest.TestCase):
    def test_exact_against_composition(self):
        rng = np.random.default_rng(520)
        order = np.sort(rng.uniform(.5, 5., (8192, 5)), 1)
        alpha = rng.uniform(.03, .95, order.shape)
        d = rng.uniform(.5, 5., len(alpha))
        a0, a1, _, a3, a4 = alpha.T
        p = a0*order[:, 0]+(1.-a0)*a1*order[:, 1]
        m = a3*order[:, 3]+(1.-a3)*a4*order[:, 4]
        l, h, valid = absorb_interval((1.-a0)*(1.-a1), p, a3+(1.-a3)*a4, m, order[:, 2], d)
        for value in np.linspace(0., 1., 33):
            alpha[:, 2] = value
            trans = np.cumprod(np.column_stack((np.ones(len(alpha)), 1.-alpha[:, :-1])), 1)
            weights = trans*alpha
            mass = weights.sum(1)
            ok = (mass >= .5) & (np.abs((weights*order).sum(1)/mass-d) <= .1)
            np.testing.assert_array_equal(ok, valid & (value>=l) & (value<=h))

    def test_no_visibility_or_no_support(self):
        l, h, yes = absorb_interval(0., 1.5, 0., 0., 3., 1.5)
        self.assertTrue(yes)
        self.assertEqual((float(l), float(h)), (0., 1.))
        self.assertFalse(absorb_interval(0., 1.5, 0., 0., 3., 2.)[2])
        self.assertFalse(absorb_interval(1., 0., 0., 0., 3., 2.)[2])
        self.assertEqual(float(absorb_interval(1., 0., 0., 0., 2., 2.)[0]), .5)

    def test_bound_is_tight(self):
        rng = np.random.default_rng(311)
        delta = rng.uniform(.31, 4.9, 8192)
        radius = rng.uniform(.4, 12., len(delta))
        peak = rng.uniform(.72, .999, len(delta))
        edge = margin(delta, radius, peak)
        ok = edge >= 0.
        self.assertGreater(int(ok.sum()), 900)
        lo, hi, valid = widths(delta, radius, np.maximum(edge-1.e-6, 0.), peak)
        np.testing.assert_array_equal(ok, valid)
        self.assertFalse(widths(delta, radius, np.maximum(edge+1.e-6, 0.), peak)[2].any())
        mid = (lo[ok]+hi[ok])*.5
        e = np.maximum(edge[ok]-1.e-6, 0.)
        high = peak[ok]*np.exp(-.5*(e/mid)**2)
        leak = peak[ok]*np.exp(-.5*((radius[ok]-e)/mid)**2)
        self.assertTrue(((1.-high)*delta[ok] <= .10000000001).all())
        self.assertTrue((leak*delta[ok] <= .10000000001).all())

    def test_pixel_floor_and_wrong_domain(self):
        self.assertFalse(widths(1., .40, 0.)[2])
        self.assertTrue(widths(1., .40, 0., floor=.01)[2])
        self.assertFalse(widths(1., 3., 0., peak=.8)[2])
        self.assertAlmostEqual(float(margin(1., 3., peak=.9)), 0.)
        with self.assertRaises(ValueError):
            widths(.1, 1., 0.)
        with self.assertRaises(ValueError):
            absorb_interval(2., 0., 0., 0., .1, .1)
