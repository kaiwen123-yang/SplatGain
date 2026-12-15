"""Numerical checks for visibility in fixed, ordered 3DGS ray samples."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.s1_visibility import composite, finite_difference, log_weight_softmax, run


class VisibilityChecks(unittest.TestCase):
    def setUp(self):
        self.bg = np.array([.4, .6, .1, 0.])
        self.v = np.array([[.9, .2, .1, .25], [.2, .3, .9, .75]])

    def test_uncovered_ray_and_masked_softmax(self):
        y, w, jac = composite([], self.v[:0], self.bg)
        np.testing.assert_array_equal(y, self.bg)
        np.testing.assert_array_equal(w, [1.])
        self.assertEqual(jac.shape, (0, 4))
        y, w, jac = composite([0., 0.], self.v, self.bg)
        np.testing.assert_array_equal(y, self.bg)
        np.testing.assert_array_equal(jac, self.v-self.bg)
        np.testing.assert_array_equal(log_weight_softmax(w, np.vstack([self.v, self.bg])), y)
        with self.assertRaises(ValueError):
            log_weight_softmax(w[:-1], self.v)

    def test_full_occlusion(self):
        y, w, jac = composite([1., .8], self.v, self.bg)
        np.testing.assert_array_equal(y, self.v[0])
        np.testing.assert_array_equal(w, [1., 0., 0.])
        np.testing.assert_array_equal(jac[1], np.zeros(4))
        np.testing.assert_allclose(jac[0], self.v[0] - (.8*self.v[1]+.2*self.bg))
        np.testing.assert_array_equal(log_weight_softmax(w, np.vstack([self.v, self.bg])), y)

    def test_order_and_depth_moment(self):
        a = np.array([.5, .25])
        y, w, _ = composite(a, self.v, self.bg)
        np.testing.assert_array_equal(w, [.5, .125, .375])
        self.assertEqual(y[-1], .5*.25+.125*.75)
        rev = composite(a[::-1], self.v[::-1], self.bg)[0]
        np.testing.assert_allclose(y - rev, a.prod()*(self.v[0]-self.v[1]))

    def test_opacity_sign_can_reverse_value_allocation(self):
        v = np.array([[.2], [.9]])
        a = np.array([.5, .8])
        target = np.array([.1])
        y, w, jac = composite(a, v, [.0])
        grad = jac @ (y-target)
        proxy = w[:-1]*(v @ (y-target))
        self.assertLess(grad[0], 0.)
        self.assertGreater(proxy[0], 0.)
        np.testing.assert_allclose(grad, finite_difference(a, v, [.0], target, 1.e-5),
                                   rtol=0., atol=1.e-10)

    def test_invalid_alpha_or_step(self):
        for invalid in ([1.01, .4], [-.01, .4], [np.nan, .4], [.4]):
            with self.assertRaises(ValueError):
                composite(invalid, self.v, self.bg)
        with self.assertRaises(ValueError):
            finite_difference(np.array([1., .4]), self.v, self.bg, self.bg, 1.e-5)

    def test_synthetic_reference(self):
        result = run()
        self.assertEqual(result["sign_support"], 2304)
        self.assertEqual(result["gradients"]["signed_suffix"]["wrong_sign"], 0)
        self.assertLess(result["gradients"]["signed_suffix"]["max_abs"], 1.e-9)
        self.assertGreater(result["gradients"]["value_allocation_proxy"]["wrong_sign"], 0)
        self.assertLess(result["forward"]["log_visible_with_bg"]["max_abs"], 1.e-14)
        self.assertGreater(result["forward"]["log_visible_no_bg"]["rgb_mae"], .01)


if __name__ == "__main__":
    unittest.main()
