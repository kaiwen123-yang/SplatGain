"""Check B2 overlap identities against explicit removal and ray traversal."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.b2_interactions import band_gap, _active, _project
from splatgain.decision import first_hit
from splatgain.real.sequence import Frame


class InteractionTests(unittest.TestCase):
    def test_complementarity_redundancy_and_saturation(self):
        upper = np.array([[.30, .30], [.6, .6], [1., 1.], [.30, 0.]])
        out = band_gap(np.ones(4), np.ones(4), np.zeros_like(upper), upper)
        np.testing.assert_array_equal(out["gap"], [1, -1, -1, 0])
        np.testing.assert_allclose(out["gap_mass"], [-.09, -.36, -1., 0.])
        self.assertLess(out["identity_error"].max(), 1e-14)

    def test_lower_prefix_flips_sign(self):
        # Old point in band always hits. Each occluder alone hides it.
        a = np.array([[.6, .6]])
        test = band_gap([1.], [0.], a, a)
        np.testing.assert_array_equal(test["gap"], [1])
        np.testing.assert_allclose(test["gap_mass"], [.36])
        both = band_gap([1.], [1.], a, a)
        np.testing.assert_allclose(both["gap_mass"], [0.])
        np.testing.assert_array_equal(both["gap"], [0])

    def test_full_action_pair_and_higher_order_contributions(self):
        # At q=.5 the three rows require respectively 2, 1, and 3 hits.
        # The first two have identical net gaps with very different orders.
        upper = np.repeat(np.array([[.30], [.60], [.21]]), 3, axis=1)
        v = band_gap(np.ones(3), np.ones(3), np.zeros_like(upper), upper)
        np.testing.assert_array_equal(v["gap"], [-1, -1, 2])
        np.testing.assert_array_equal(v["pairs"], [-3, 0, 3])
        np.testing.assert_array_equal(v["remainder"], [2, -1, -1])

    def test_uniform_threshold_integral_and_explicit_deletion(self):
        # For each subset the correct-depth indicator is a step function of q.
        # Integrate at the centers of its exact constant intervals.
        z = np.array([.7, .9, 1.0, 1.1, 1.3])
        vals = np.array([.12, .26, .2, .37, .52])
        old_t = 1 - vals[0]
        lo = np.where(z[1:] < .9, vals[1:], 0.)[None, :]
        hi = np.where(z[1:] <= 1.1, vals[1:], 0.)[None, :]
        subsets = [np.arange(1), np.arange(5)] + [np.delete(np.arange(5), j) for j in range(1, 5)]
        endpoints = np.unique(np.r_[0., 1., np.concatenate(
            [1 - np.cumprod(1 - vals[ids]) for ids in subsets])])
        integral = 0.
        for left, right in zip(endpoints, endpoints[1:]):
            q = (left + right) / 2
            truth = [int(.9 <= first_hit(z[ids], vals[ids], q) <= 1.1) for ids in subsets]
            gamma = sum(truth[1] - d for d in truth[2:]) - (truth[1] - truth[0])
            predicted = band_gap([old_t], [old_t], lo, hi, q)
            self.assertEqual(predicted["gap"][0], gamma)
            integral += gamma * (right - left)
        self.assertAlmostEqual(integral, predicted["gap_mass"][0])

    def test_random_higher_order(self):
        rng = np.random.default_rng(48)
        for n in (0, 1, 2, 5, 48):
            t0 = rng.random(37)
            t1 = t0 * rng.random(37)
            a = rng.random((37, n))
            lo = a * (rng.random((37, n)) < .5)
            v = band_gap(t0, t1, lo, a)
            self.assertLess(v["identity_error"].max(), 1e-13)
            if n < 2:
                self.assertFalse(np.any(v["gap"]) or np.any(v["gap_mass"]))

    def test_projection_limits_occlusion_and_invalid_reference(self):
        # Choose a point at depth 1 and reference values giving endpoint equality.
        def view(depth):
            return Frame("test", 0., np.array([[10., 0., 0.], [0., 10., 0.], [0., 0., 1.]]),
                         np.eye(4), np.zeros((1, 2, 3)), np.array([[depth, 0.]]))
        points = np.array([[0., 0., 1., .1, .2, .2, .2, .30],
                           [0., 0., 1., .1, .2, .2, .2, .30]], np.float32)
        for gt in (1.1, .9):
            cache = _project(points, view(gt))
            rays, *_, data = _active(cache, points[:0], points, 2)
            np.testing.assert_array_equal(rays, [0])
            np.testing.assert_array_equal(data["gap"], [1])
        cache = _project(points, view(.8))
        self.assertEqual(len(_active(cache, points[:0], points, 2)[0]), 0)

    def test_reject_invalid_endpoints(self):
        for args in (([.1], [.3], [[0]], [[.1]]),
                     ([1], [1], [[.2]], [[.1]]), ([1], [0], [[0]], [[np.nan]])):
            with self.assertRaises(ValueError):
                band_gap(*args)
