import unittest

import numpy as np

from experiments.v3_track_cost import drift
from splatgain.odometry import motion


class Tail(unittest.TestCase):
    def test_missing_first_map_frame(self):
        path = {i: motion([.01*i, .002*i*i, .1], [0., 0., .003*i]) for i in range(0, 33, 8)}
        times = np.arange(33, dtype=float)*.03+10.
        origin = motion([.6, .5, .3], [.4, .1, -.2])
        references = {times[i]: origin @ pose for i, pose in path.items() if i >= 8}
        recovered, stats, rows = drift(path, references, times)
        self.assertEqual(stats["origin"], 8)
        self.assertEqual(stats["matched"], 4)
        np.testing.assert_allclose(recovered, origin, atol=1.e-12)
        self.assertLess(stats["sum_first_m"], 1.e-10)
        self.assertLess(stats["sum_step_deg"], 1.e-10)
        self.assertEqual([r["index"] for r in rows], [8, 16, 24, 32])
        with self.assertRaises(ValueError):
            drift(path, {}, times)
