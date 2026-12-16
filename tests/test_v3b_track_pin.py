import unittest

import numpy as np

from splatgain.odometry import motion
from splatgain.v3b_track import Anchor, active_graph


class Pinned(unittest.TestCase):
    def test_same_time_edges_decline_to_a_distinct_endpoint(self):
        def T(x):
            return motion([x, 0., 0.], np.zeros(3))
        active = [Anchor(i*8, T(.01*i), None, None, T(.01)) for i in range(16)]
        votes = [T(.45), T(.46)]
        soft, _ = active_graph(active, T(.16), votes)
        hard, stats = active_graph(active, T(.16), votes, pinned=True)
        np.testing.assert_allclose(hard[0], T(.0), atol=1.e-12)
        np.testing.assert_allclose(hard[-1], T(.455), atol=1.e-12)
        self.assertGreater(stats["soft_error_mm"], stats["pin_error_mm"])
        self.assertAlmostEqual(stats["soft_mm"], 1000*abs(soft[-1][0, 3]-.16))
        self.assertLessEqual(stats["final_cost"], stats["initial_cost"])
        self.assertLess(stats["max_edge_mm"], 60.)

    def test_two_constraints_required(self):
        active = [Anchor(i*8, np.eye(4), None, None, np.eye(4)) for i in range(4)]
        with self.assertRaises(ValueError):
            active_graph(active, np.eye(4), [np.eye(4)], pinned=True)
