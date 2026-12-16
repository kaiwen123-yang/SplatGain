import unittest

import numpy as np

from experiments.s9_prealign import align, cells, optimize, ARMS
from experiments.s8_window import center
from splatgain.real.sequence import Frame
from splatgain.window import LIMIT


class Prealignment(unittest.TestCase):
    def setUp(self):
        K = np.array([[96.,0.,79.5], [0.,96.,59.5], [0.,0.,1.]])
        y, x = np.indices((120,160))
        z = np.where(x < 67, 1., 2.)
        z[y < 12] = 0.
        self.frame = Frame("a", 0., K, np.eye(4), np.ones((120,160,3))*.5, z)

    def test_grid_stratification(self):
        self.assertEqual(len(set(ARMS)), 7)
        self.assertEqual(cells(self.frame, "tracks"), [])
        x, y = center(self.frame)//20
        self.assertEqual(cells(self.frame, "local"), [8*y+x])
        ids = cells(self.frame, "spread")
        self.assertIn(8*y+x, ids)
        self.assertEqual([(i//16, i%8//2) for i in ids],
                         [(r,c) for r in range(3) for c in range(4)])

    def test_robust_cost_and_tile_averaging(self):
        def solve(n):
            def loss(x):
                image = np.array([1.2-x[0], 2.-x[2], 8.-x[1]])
                return np.tile(image,n), np.array([.6-x[0]]), n
            return optimize(loss)
        x, before, after, count = solve(1)
        self.assertLess(after, before)
        self.assertLessEqual(count, 17)
        self.assertGreater(x[0], 0.)
        self.assertTrue(np.all(np.abs(x) <= LIMIT[:6]))
        many, start, end, _ = solve(12)
        np.testing.assert_allclose(many,x,atol=1e-12)
        np.testing.assert_allclose([start,end],[before,after],atol=1e-12)

    def test_pose_only_render_and_track_only_control(self):
        field = {"ids":np.arange(3)}
        tracks = (np.zeros((0,3)), np.zeros((0,2)))
        calls = []
        def renderer(old, K, T, size):
            self.assertIs(old, field)
            np.testing.assert_array_equal(old["ids"],[0,1,2])
            pred = np.zeros((*size,6))
            pred[...,:3] = .45+T[0,3]*10.
            pred[...,3] = self.frame.depth
            pred[...,4] = 1.
            calls.append(T.copy())
            return (pred,)
        for region in ("local", "spread"):
            calls.clear()
            T, info = align(field,self.frame,tracks,region,renderer)
            self.assertEqual(info["evaluations"],len(calls))
            self.assertLess(info["fit"], info["initial"])
            self.assertGreater(T[0,3],0.)
            np.testing.assert_array_equal(self.frame.pose,np.eye(4))
        calls.clear()
        T, info = align(field,self.frame,tracks,"tracks",renderer)
        self.assertFalse(calls)
        self.assertEqual(info["fit"],0.)
        np.testing.assert_array_equal(T,np.eye(4))
