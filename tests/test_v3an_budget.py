import unittest
import os
import numpy as np

from splatgain.v3x_compact import pack, unpack
from splatgain.v3an_budget import bound, revise_peak, emit


def field(n):
    g = np.zeros((n, 14), "f")
    g[:, 2] = 1.5
    g[:, 3] = 1.
    g[:, 7:10] = [.006, .006, .0012]
    g[:, 10] = .8
    g[:, 11] = .4
    return unpack(pack(g))


class OpticalBudget(unittest.TestCase):
    def test_bound_saturates_with_imperfect_background(self):
        rng = np.random.default_rng(953)
        gap = rng.uniform(.100001, 7., 8192)
        beta = rng.uniform(.5, 1., 8192)
        eta = .04
        t = -np.expm1(-bound(gap))
        error = (gap*t+eta*beta*(1.-t))/(t+beta*(1.-t))
        self.assertLessEqual(error.max(), .1+1.e-12)
        limiting = (gap*t+eta*.5*(1.-t))/(t+.5*(1.-t))
        np.testing.assert_allclose(limiting, .1, atol=1.e-11)

    def test_fractional_retention(self):
        rng = np.random.default_rng(33)
        a = rng.uniform(.01, .92, (4096, 14))
        peaks = np.rint(a*255.)/255.
        k = rng.uniform(.02, 1., a.shape)
        tau = -np.log1p(-peaks*k)
        allowance = bound(rng.uniform(.11, 3., len(a)))
        u = np.minimum(1., allowance/tau.sum(1))
        v = np.floor(peaks*u[:, None]*255.)/255.
        self.assertTrue((-np.log1p(-v*k).sum(1) <= allowance+1.e-12).all())

    def test_quantization_and_preservation(self):
        data = pack(field(8))
        after = emit(data, np.array([0, 10, 20], "u1"))
        mask = np.flatnonzero(np.frombuffer(data[:-32], "u1") != np.frombuffer(after[:-32], "u1"))
        np.testing.assert_array_equal(mask, [52, 68, 84])
        self.assertEqual(len(data), len(after))
        with self.assertRaises(AssertionError):
            emit(data, np.array([255], "u1"))

    @unittest.skipUnless(os.getenv("SG_OPTICAL_LIB"), "set SG_OPTICAL_LIB")
    def test_aggregate_budget_not_a_per_point_cap(self):
        K = np.array([[131.25, 0., 80.], [0., 131.25, 60.], [0., 0., 1.]])
        T = np.eye(4)[None]
        z = np.zeros((1, 120, 160), "f")
        z[0, 60, 80] = 2.5
        for n in (1, 2, 8, 64):
            g = field(n)
            eligible = np.ones(n, dtype=bool)
            result, stats = revise_peak(os.environ["SG_OPTICAL_LIB"], g, eligible, T, K, z)
            expected = np.floor(204*float(bound(1.))/(n*(-np.log1p(-.8))))
            np.testing.assert_array_equal(result, np.full(n, expected))
            self.assertEqual((stats["rays"], stats["blocked"], stats["violations"]), (1, 0, 0))
            eligible[-1] = False
            result, stats = revise_peak(os.environ["SG_OPTICAL_LIB"], g, eligible, T, K, z)
            self.assertEqual(result[-1], 204)
            if n>1:
                self.assertEqual(stats["blocked"], 1)
                self.assertFalse(result[:-1].any())

    @unittest.skipUnless(os.getenv("SG_OPTICAL_LIB"), "set SG_OPTICAL_LIB")
    def test_multiple_offsets_and_tail(self):
        K = np.array([[131.25, 0., 80.], [0., 131.25, 60.], [0., 0., 1.]])
        T = np.tile(np.eye(4), (2, 1, 1))
        T[1, 0, 3] = 1.5/131.25
        z = np.zeros((2, 120, 160), "f")
        z[:, 60, 80] = [1.1, 3.]
        a = field(6)
        a[-1, 2] = 3.5
        result, info = revise_peak(os.environ["SG_OPTICAL_LIB"], a, np.ones(6, dtype=bool), T, K, z)
        kernel = np.exp(-.5/((131.25*.006/1.5)**2+.09/16.))
        self.assertTrue((result[:-1] < 204).all())
        self.assertEqual(result[-1], 204)
        self.assertEqual(info["rays"], 1)
        self.assertLessEqual(-np.log1p(-kernel*result[:-1]/255.).sum(), bound(1.5))
