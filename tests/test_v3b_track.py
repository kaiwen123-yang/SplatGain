"""Sensor-only frontend, online revision scope and immutable map borrowing."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from splatgain.odometry import Observation, motion
from splatgain.real.sequence import Frame
from splatgain.seedmap import SeedMap
from splatgain.stream import SensorFrame
from splatgain.v3b_track import Anchor, Frontend, active_graph


def sensor(i):
    K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
    rgb = np.random.default_rng(42).random((240, 320, 3), dtype=np.float32)
    return SensorFrame(str(i), i/30, K, np.roll(rgb, i, axis=1), np.full((240, 320), 1.5, np.float32))


def translation(x):
    return motion([x, 0., 0.], np.zeros(3))


class FrontendChecks(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)

    def test_causal_replay_and_borrow(self):
        traces = []
        for _ in range(2):
            front = Frontend()
            first = sensor(0)
            grid = first.K.copy()
            grid[:2] /= 4.
            model = SeedMap()
            model.update(Frame(first.uid, first.time, grid, np.eye(4), first.rgb[::4, ::4], first.depth[::4, ::4]))
            digest = model.fingerprint
            rows = []
            for i in range(17):
                if i and i % 8 == 0:
                    front.attach_map(model)
                T, revised, info = front.push(i, sensor(i))
                self.assertIsNone(front.model)
                self.assertIsNotNone(T)
                self.assertTrue(all(k < i and k % 8 == 0 for k in revised))
                rows.append(T)
                if i == 8:
                    self.assertEqual(info["map_attached"], 1)
                    self.assertGreater(info["map_rays"], 0)
            self.assertEqual(digest, model.fingerprint)
            traces.append(rows)
        np.testing.assert_allclose(traces[0], traces[1], atol=1.e-11)

    def test_failed_step_and_recovery(self):
        front = Frontend(mode="R0")
        front.push(0, sensor(0))
        front.attach_map(SeedMap())
        empty = SensorFrame("1", 1/30, sensor(0).K, None, None)
        T, changes, info = front.push(1, empty)
        self.assertIsNone(T)
        self.assertIsNone(front.model)
        self.assertFalse(changes)
        self.assertEqual(info["accepted"], 0)
        with self.assertRaises(ValueError):
            front.push(1, sensor(1))
        with patch.object(front.tracker, "push", return_value=(None, dict(status="few_inliers"))), \
                patch("splatgain.v3b_track.wide_match", return_value=(None, dict(status="weak"))), \
                patch("splatgain.v3b_track.recover", return_value=(translation(.02), "accept")):
            T, _, event = front.push(2, sensor(2))
        self.assertEqual(event["recovery"], "R0")
        self.assertEqual(event["gap_before"], 1)
        np.testing.assert_array_equal(front.tracker.pose, T)

    def test_two_votes_fix_boundary(self):
        group = [Anchor(i*8, translation(.01*i), None, None, translation(.01)) for i in range(5)]
        with self.assertRaises(ValueError):
            active_graph(group, translation(.05), [translation(0.)])
        poses, info = active_graph(group, translation(.05), [translation(.0), translation(.001)])
        np.testing.assert_array_equal(poses[0], group[0].pose)
        self.assertLess(info["final_cost"], info["initial_cost"])
        self.assertLess(poses[-1][0, 3], .05)
        self.assertGreater(poses[-1][0, 3], 0.)

    def test_age_limit_and_revisions(self):
        front = Frontend(horizon=3, capacity=6)
        for i in range(0, 80, 8):
            front.anchors.append(Anchor(i, translation(i*.001), None, None, translation(.008)))
        f = sensor(80)
        obs = Observation.from_rgbd(f.time, f.K, f.rgb, f.depth)
        front.frames.append(obs)
        frozen = front.anchors[0].pose.copy()
        info = {}
        with patch("splatgain.v3b_track.register", return_value=(None, dict(status="few_matches"))), \
                patch.object(front, "_loop", return_value=((translation(.03), translation(.031)), "verified")):
            current, revised = front._key(80, obs, translation(.08), None, None, info)
        self.assertEqual(info["loop"], "accepted")
        self.assertEqual(set(revised), {64, 72})
        self.assertEqual(len(front.anchors), 6)
        self.assertLess(current[0, 3], .08)
        self.assertAlmostEqual(frozen[0, 3], .032)
        revised[72][0, 3] = 9.
        self.assertLess(front.anchors[-2].pose[0, 3], .08)
