import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.decision import (decide, feasible, first_hit, gains, robust_step,
                                tail_mean, transitions, update_price)


class DecisionTests(unittest.TestCase):
    def test_fixed_old_append_monotone(self):
        rng = np.random.default_rng(37)
        z = rng.uniform(.4, 4., (500, 9))
        a = rng.uniform(0., .3, z.shape)
        before = first_hit(z[:, :5], a[:, :5])
        self.assertTrue(np.all(first_hit(z, a) <= before))
        self.assertTrue(np.isposinf(first_hit([], [])))

    def test_occlusion_and_complementarity(self):
        self.assertEqual(first_hit([2., 1.6, 1.6], [1., .3, .3]), 1.6)
        self.assertEqual(first_hit([2., 1.6], [1., .3]), 2.)
        self.assertEqual(first_hit([2., 1.6], [1., .5]), 1.6)

    def test_paired_states_and_mask(self):
        c = transitions([2., 2., np.inf, 1., 3., 2.],
                        [1.8, np.inf, 1.9, 2.1, 3., 1.], [2.] * 5 + [np.nan])
        self.assertEqual(c.sum(), 5)
        np.testing.assert_allclose(gains(c), [.4, .4])
        self.assertEqual(c[1, 3], 1)
        with self.assertRaises(ValueError):
            transitions([2], [2], [np.nan])
        with self.assertRaises(ValueError):
            transitions([2], [np.nan], [2])

    def test_tail_fraction(self):
        self.assertAlmostEqual(tail_mean([0., 1.], .6, [.8, .2]), .5)
        self.assertAlmostEqual(tail_mean([0., 1.], 0., [.8, .2]), .2)
        self.assertAlmostEqual(tail_mean([0., 1.], .99, [.8, .2]), 1.)
        with self.assertRaises(ValueError):
            tail_mean([0], 1.)

    def test_risk_and_budget(self):
        table = {(0,): [[.45, .0], [.45, .40]], (1,): [[.2, 0.], [.2, 0.]]}
        self.assertEqual(decide([1, 1], 1, table.get).ids, (0,))
        self.assertEqual(decide([1, 1], 1, table.get, penalty=.5).ids, (1,))
        self.assertEqual(decide([1, 1], 1, table.get, harm_cap=.1).ids, (1,))
        self.assertEqual(decide([1], 0, table.get).ids, ())
        self.assertEqual(decide([1, 1], 1, table.get, price=1.).ids, ())
        self.assertEqual(len(list(feasible([1, 1, 2], 2))), 5)

    def test_feedback(self):
        self.assertEqual(update_price(0., 3., 2., .25), .25)
        self.assertEqual(update_price(.25, 1., 3., .25), 0.)

    def test_linear_bound(self):
        # r, b share a pose direction. A second component is free to refit.
        args = ([1., 4.], [[0.], [1.]], [1., 3.], [[1.], [0.]], [0.], [[1.]])
        np.testing.assert_allclose(robust_step(*args, .25, 1.), [.75, .5625])
        self.assertEqual(robust_step(*args, 1., 1.), (0., 0.))
        z = np.linspace(-.25, .25, 101)
        self.assertAlmostEqual(np.min((1 - z)**2 - (1 - z - .75)**2), .5625)
        args = (args[0], args[1], [0., 3.], *args[3:])
        self.assertEqual(robust_step(*args, 0., 1.), (0., 0.))
