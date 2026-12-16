import unittest

import numpy as np

from splatgain.odometry import motion, project, transform
from splatgain.v3_track_pair import Features, pair


class DirectPair(unittest.TestCase):
    def test_pair(self):
        rng = np.random.default_rng(307)
        K = np.array([[525., 0., 319.5], [0., 525., 239.5], [0., 0., 1.]])
        T = motion([.08, -.03, .01], [.02, .01, -.03])
        p = rng.uniform(-1., 1., (120, 3))*[.8, .6, .5]+[0., 0., 2.]
        desc = rng.normal(size=(len(p), 128)).astype(np.float32)
        def example(points):
            return Features(K, (480, 640), project(points, K), points, desc, np.empty((0, 32), np.uint8))
        estimate, report = pair(example(transform(p, T)), example(p))
        self.assertEqual(report["status"], "accepted")
        np.testing.assert_allclose(estimate, T, atol=1.e-6)
        # Corresponding pixels without consistent 3D scale do not support an edge.
        invalid, report = pair(example(transform(p, T)), example(1.2*p))
        self.assertIsNone(invalid)
        self.assertEqual(report["status"], "inconsistent")
        result, status = pair(None, example(p))
        self.assertIsNone(result)
        self.assertEqual(status["status"], "no_features")
