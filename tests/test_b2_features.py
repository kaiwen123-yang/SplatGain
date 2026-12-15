from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.b2.features import graph


class GraphTest(unittest.TestCase):
    def test_pairs(self):
        rng = np.random.default_rng(440)
        x = np.stack([np.arange(48), np.arange(48) % 5], 1)
        z = rng.random(48)
        edges, attrs, far = graph(x, z)
        self.assertEqual(len(edges), 12)
        self.assertEqual(len(far), 4)
        self.assertFalse(set(map(tuple, edges)) & set(map(tuple, far)))
        self.assertTrue((np.exp(attrs[:, 3]) - attrs[:, 0] < 1e-5).all())
        idx = rng.permutation(48)
        other, _, _ = graph(x[idx], z[idx])
        np.testing.assert_array_equal(edges, np.sort(idx[other], axis=1))

    def test_zero_candidates(self):
        self.assertEqual(graph(np.empty((0, 2)), np.empty(0))[0].shape, (0, 2))
