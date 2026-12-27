import numpy as np
import unittest
from splatgain.v3al_chronology import temporal_limit, exact_budget


class Chronology(unittest.TestCase):
    def run_series(self, seq, *, side=None, **kwargs):
        z = np.array(seq)[:, None, None]*np.ones((len(seq), 11, 11))
        if side is not None:
            z[:, 4, 6] = side
        return temporal_limit(np.array([[0., 0., 2.]]), np.array([.8]),
                              np.tile(np.eye(4), (len(seq), 1, 1)),
                              np.array([[50., 0., 5.], [0., 50., 5.], [0., 0., 1.]]), z, **kwargs)

    def test_old_surface_returns(self):
        v, n, r = self.run_series([3., 3., 3., 2.])
        self.assertEqual((v[0], n[0], r[0]), (.8, 0, True))
        q, m, _ = self.run_series([2., 3., 3., 3.])
        self.assertAlmostEqual(q[0], .1)
        self.assertEqual(m[0], 3)

    def test_one_background_observation_does_not_clear(self):
        v, n, _ = self.run_series([1., 0., 4., 1., 0.])
        self.assertEqual((v[0], n[0]), (.8, 1))

    def test_edge_protection(self):
        for x in (0., 1., 2.):
            self.assertEqual(self.run_series([4.]*5, side=x)[0][0], .8)
            self.assertAlmostEqual(self.run_series([4.]*5, side=x, robust=False)[0][0], .05)

    def test_kth_highest_conflict(self):
        self.assertAlmostEqual(self.run_series([3., 5., 2.5, 3.5])[0][0], .1)

    def test_equal_integer_mass(self):
        rng = np.random.default_rng(999)
        for n in (1, 13, 1000):
            a = rng.integers(0, 256, n).astype("f")/255.
            b = a*rng.uniform(size=n)
            q = exact_budget(a, b)
            self.assertTrue((q <= a).all())
            self.assertEqual(np.rint(255*q).sum(), np.rint(255*b).sum())
