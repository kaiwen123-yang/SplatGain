import unittest

import numpy as np

from experiments.s9_components import contributions, switched
from splatgain.window import Choice


class Parts(unittest.TestCase):
    def test_all_controlled_components(self):
        original = Choice(np.arange(1., 9.), 2, 1.)
        for m in range(16):
            c = switched(original, m)
            self.assertEqual(c.action, 2 if m & 8 else 3)
            np.testing.assert_equal(c.x, original.x * np.array([m&1]*6+[bool(m&2), bool(m&4)]))
        np.testing.assert_equal(original.x, np.arange(1., 9.))
        with self.assertRaises(ValueError):
            switched(original, 16)

    def test_pairwise_and_four_way_interactions(self):
        f = {m:3+2*(m&1)+8*((m&6)==6)-4*(m==15) for m in range(16)}
        np.testing.assert_allclose(contributions(f), [1,3,3,-1])
        with self.assertRaises(ValueError):
            contributions({0:0,15:10})
