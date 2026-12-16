"""Controlled loop impostors; the separate RGB-D sequence tests use real images."""
import unittest
from unittest.mock import patch

import numpy as np

from splatgain.odometry import motion
from splatgain.v3_track_loop import Record, departed, relocalize


class Loops(unittest.TestCase):
    def setUp(self):
        self.desc = np.random.default_rng(1001).integers(0, 255, (50, 32), dtype=np.uint8)
        self.records = [Record(i, self.desc, np.eye(4)) for i in [0, 8]]
        self.records.append(Record(48, self.desc, motion([1., 0., 0.], [0., 0., 0.])))
        self.stats = dict(inliers=45, depth_verified=43, status="accepted")

    def test_disagreement(self):
        wrong = motion([.20, 0., 0.], [0., 0., 0.])
        self.assertTrue(departed(self.records, 0))
        with patch("splatgain.v3_track_loop.descriptor", return_value=self.desc), patch(
                "splatgain.v3_track_loop.wide_match", side_effect=[(wrong, self.stats), (np.eye(4), self.stats)]):
            pose, events = relocalize(self.records, 112, None, lambda i: None, np.eye(4))
        self.assertIsNone(pose)
        self.assertEqual(events[-1]["status"], "disagree")

    def test_unverified(self):
        with patch("splatgain.v3_track_loop.descriptor", return_value=self.desc), patch(
                "splatgain.v3_track_loop.wide_match",
                return_value=(np.eye(4), dict(self.stats, depth_verified=3))):
            pose, events = relocalize(self.records, 112, None, lambda i: None, np.eye(4))
        self.assertIsNone(pose)
        self.assertEqual(events[-1]["status"], "weak")

    def test_only_one_view(self):
        with patch("splatgain.v3_track_loop.descriptor", return_value=self.desc), patch(
                "splatgain.v3_track_loop.wide_match", return_value=(np.eye(4), self.stats)):
            pose, events = relocalize(self.records[:1], 112, None, lambda i: None, force=True)
        self.assertIsNone(pose)
        self.assertEqual(events[-1]["status"], "unconfirmed")

    def test_recovery(self):
        with patch("splatgain.v3_track_loop.descriptor", return_value=self.desc), patch(
                "splatgain.v3_track_loop.wide_match", return_value=(np.eye(4), self.stats)):
            pose, events = relocalize(self.records[:2], 112, None, lambda i: None, force=True)
        np.testing.assert_allclose(pose, np.eye(4))
        self.assertEqual([e["status"] for e in events], ["support", "accepted"])

    def test_no_departure(self):
        with patch("splatgain.v3_track_loop.descriptor", return_value=self.desc):
            pose, events = relocalize(self.records[:2], 112, None, lambda i: None, np.eye(4))
        self.assertIsNone(pose)
        self.assertEqual(events[-1]["status"], "no_departure")
