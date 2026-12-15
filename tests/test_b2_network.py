import sys
from pathlib import Path
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.b2.network import forward, init, choose
from splatgain.b2.features import graph


class LearnableSet(unittest.TestCase):
    def test_conditional_deletion(self):
        m = np.array([1., 2., 3.])
        edge = np.array([[0, 1]])
        # If 0 is deleted then removing 1 changes the objective by -2-4.
        np.testing.assert_array_equal(choose(m, edge, None, 1, np.arange(3)), [2])
        np.testing.assert_array_equal(choose(m, edge, np.array([-4.]), 1, np.arange(3)), [1])

    def test_exact_quadratic_identity(self):
        rng = np.random.default_rng(148)
        m = rng.normal(size=8)
        q = np.triu(rng.normal(size=(8, 8)), 1)
        def v(x):
            return m @ x + x @ q @ x
        x = np.ones(8)
        a = np.eye(8)
        single = [v(x)-v(x-r) for r in a]
        for deleted in ([0, 2], [2, 4, 6, 7], list(range(8))):
            diff = v(x-a[deleted].sum(0))-v(x)
            approx = -sum(single[i] for i in deleted)
            for i in deleted:
                for j in deleted:
                    if i < j:
                        approx += v(x)-v(x-a[i])-v(x-a[j])+v(x-a[i]-a[j])
            self.assertAlmostEqual(diff, approx)

    def test_relabel_and_symmetry(self):
        rng = np.random.default_rng(33)
        params = init(7)
        xyz = rng.random((48,3))*10
        f = rng.normal(size=(1,48,13)).astype("f")
        e, a, _ = graph(xyz[:, :2], xyz[:, 2])
        m, p = forward(f, e[None], a[None], params, "interaction")
        idx = rng.permutation(48)
        inv = np.argsort(idx)
        e2 = inv[e[:, ::-1]]
        a2 = a.copy()
        a2[:, 2] *= -1
        m2, p2 = forward(f[:,idx], e2[None], a2[None], params, "interaction")
        np.testing.assert_allclose(m, m2[:,inv], atol=2e-6)
        np.testing.assert_allclose(p, p2, atol=2e-6)
        kept = choose(m[0], e, p[0], 36, np.arange(48))
        other = choose(m2[0], e2, p2[0], 36, idx)
        np.testing.assert_array_equal(kept, np.sort(idx[other]))

    def test_no_edges(self):
        f = np.zeros((1, 1, 13), dtype=np.float32)
        for mode in ("mlp", "plain", "interaction"):
            m, p = forward(f,np.empty((1,0,2),int),np.empty((1,0,4),"f"),init(1),mode)
            self.assertTrue(np.isfinite(m).all())
            self.assertEqual(p.size, 0)
