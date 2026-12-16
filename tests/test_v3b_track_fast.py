import unittest

import cv2
import numpy as np

from splatgain.odometry import Observation
from splatgain.stream import SensorFrame
from splatgain.v3b_track_fast import FastFrontend, align, compact, reduced


class Fast(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.K = np.array([[525., 0., 319.5], [0., 525., 239.5], [0., 0., 1.]])
        self.rgb = np.random.default_rng(271).random((480, 640, 3), dtype=np.float32)
        self.z = np.full((480, 640), 1.8, np.float32)

    def test_full_sensor_and_half_projection(self):
        a = Observation.from_rgbd(0., self.K, self.rgb, self.z)
        b = Observation.from_rgbd(.1, self.K, np.roll(self.rgb, 4, axis=1), self.z)
        half = reduced(a)
        self.assertEqual(half.gray.shape, (240, 320))
        np.testing.assert_allclose(2*half.K[:2], self.K[:2])
        T, detail = align(a, b)
        self.assertEqual(detail["status"], "accepted")
        self.assertLess(abs(T[0, 3]-4*1.8/525), .002)
        self.assertLess(abs(T[1, 3]), .002)
        features = compact(a)
        self.assertIsNotNone(features)
        self.assertEqual(features.shape, (480, 640))
        self.assertEqual(features.vector.shape, (4096,))

    def test_repeatability(self):
        paths = []
        for _ in range(2):
            front = FastFrontend()
            rows = []
            for i in range(17):
                pose, revisions, info = front.push(i, SensorFrame(
                    str(i), i/30., self.K, np.roll(self.rgb, i, axis=1), self.z))
                self.assertIsNotNone(pose)
                self.assertEqual(revisions, {})
                self.assertEqual(info["ba"], "off")
                rows.append(pose)
            paths.append(np.asarray(rows))
        np.testing.assert_allclose(*paths, atol=1.e-12)

    def test_full_direct_is_an_explicit_opt_in(self):
        from unittest.mock import patch
        with patch("splatgain.v3b_track_fast.align", return_value="light") as light, \
                patch("splatgain.v3b_track_fast.register", return_value="original") as direct:
            self.assertEqual(FastFrontend()._direct(None, None), "light")
            self.assertEqual(FastFrontend(direct_full=True)._direct(None, None), "original")
            light.assert_called_once_with(None, None, count=320)
            direct.assert_called_once_with(None, None)
