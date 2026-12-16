import unittest

import numpy as np

from splatgain.odometry import motion
from splatgain.v3_track_graph import Factor, residual_jacobian, solve


class Graph(unittest.TestCase):
    def test_jacobians(self):
        A = motion([1., .04, .03], [0., .4, .3])
        B = motion([.7, -.3, .6], [.05, .02, .07])
        T = motion([.1, .6, .4], [-.1, .2, .6])
        _, J, K = residual_jacobian(A, B, T)
        for i in range(6):
            d = np.eye(6)[i]*1.e-6
            E = motion(d[:3], d[3:])
            F = motion(-d[:3], -d[3:])
            a = (residual_jacobian(A@E, B, T)[0]-residual_jacobian(A@F, B, T)[0])/2.e-6
            b = (residual_jacobian(A, B@E, T)[0]-residual_jacobian(A, B@F, T)[0])/2.e-6
            np.testing.assert_allclose(a, J[:, i], atol=1.e-8)
            np.testing.assert_allclose(b, K[:, i], atol=1.e-8)

    def test_loop_with_gauge(self):
        poses = [motion([i*.008, 0., 0.], [0., 0., 0.]) for i in range(10)]
        factors = [Factor(i-1, i, poses[1], False) for i in range(1, 10)]
        unchanged, audit = solve(poses, factors)
        np.testing.assert_allclose(unchanged, poses)
        self.assertEqual(audit["solved"], 0)
        repaired, audit = solve(poses, factors+[Factor(0, 9, np.eye(4), True)])
        np.testing.assert_array_equal(poses[0], repaired[0])
        self.assertLess(audit["final_cost"], audit["initial_cost"])
        self.assertLess(repaired[-1][0, 3], poses[-1][0, 3])
        self.assertGreater(repaired[-1][0, 3], 0.)

class GaugeAndPrefix(unittest.TestCase):
    def test_alignment(self):
        from experiments.v3_track_gauge import rigid
        initial = [motion(t, [0., .1*j, .2*j]) for j, t in enumerate(
                   ([0., 0., 0.], [.2, 0., .1], [0., 1., .2], [-.1, .3, .2]))]
        offset = motion([.04, .05, -.03], [.3, .02, -.1])
        ref = [offset @ T for T in initial]
        np.testing.assert_array_equal(rigid(initial, ref, "first"), np.eye(4))
        for method in ("centres", "orientations"):
            np.testing.assert_allclose(rigid(initial, ref, method), offset, atol=1.e-12)
        with self.assertRaises(ValueError):
            rigid(initial[:1]*3, ref[:1]*3, "centres")

    def test_prefix_freezes_receipt(self):
        from experiments.v3_track_prefix import PrefixGraph
        g = PrefixGraph()
        step = motion([.01, 0., 0.], [0., 0., 0.])
        poses = [np.linalg.matrix_power(step, i) for i in range(5)]
        for i in range(3):
            self.assertIsNone(g.push(8*i, poses[i], poses[i], []))
        issued = g.poses[-1]
        with self.assertRaises(ValueError):
            g.push(24, poses[3], np.eye(4), [0, 32])
        with self.assertRaises(ValueError):
            g.push(24, poses[3], np.eye(4), [0, 0])
        event = g.push(24, poses[3], np.eye(4), [0, 8])
        self.assertLess(event["final_cost"], event["initial_cost"])
        self.assertLess(g.poses[2][0, 3], issued[0, 3])
        np.testing.assert_array_equal(issued, poses[2])
        g.push(32, poses[4], np.eye(4), [])
        np.testing.assert_allclose(g.poses[-1], g.poses[-2] @ step, atol=1.e-12)
