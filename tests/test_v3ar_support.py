import unittest
import numpy as np
try:
    from splatgain.v3ar_support import correction, select
except ImportError:
    select = None


@unittest.skipIf(select is None, "requires scipy")
class PairSupport(unittest.TestCase):
    def setUp(self):
        self.p = np.tile(np.eye(4), (36,1,1))
        self.cloud = np.random.default_rng(909).normal(size=(80,3))
        self.p[:,0,3] = np.linspace(0,.18,36)

    def link(self, i, j, dx=.035):
        x = self.cloud-self.p[i,:3,3]
        y = self.cloud-self.p[j,:3,3]+np.array([dx,0.,0.])
        return i,j,x,y,1.

    def test_disjoint_and_inconsistent(self):
        edges = [self.link(1,14), self.link(2,15), self.link(3,16), self.link(4,17,.3), self.link(20,22)]
        group, n = select(self.p,edges)
        np.testing.assert_array_equal(n, [2,2,2,0,0])
        self.assertEqual([x[0] for x in group], [1,2,3,20])
        np.testing.assert_allclose(correction(self.p, *edges[0][:-1])[:3,3], [.035,0.,0.],atol=1.e-12)

    def test_shared_image_does_not_count_twice(self):
        edges = [self.link(1,14), self.link(2,15), self.link(2,16), self.link(2,17)]
        g, counts = select(self.p, edges)
        self.assertEqual(len(g),0)
        self.assertEqual(int(counts[0]),1)
        with self.assertRaises(ValueError):
            select(self.p,[self.link(5,4)])
