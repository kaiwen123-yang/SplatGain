import unittest
from unittest.mock import patch

import numpy as np

from experiments.v3_track import dump
from experiments.v3_track_recover import fallback
from experiments.v3_track_recovery_map import lock_slots
from experiments.v3_track_recovery_report import trajectories
from splatgain.odometry import Observation


class Recovery(unittest.TestCase):
    def test_fallback_requires_history(self):
        def obs(j):
            return Observation(float(j), np.eye(3), np.zeros((80, 80), np.uint8), np.ones((80, 80)))

        history = [(i, obs(i), np.eye(4)) for i in range(3)]
        self.assertIsNone(fallback(history[:2], obs(3))[0])
        self.assertIsNone(fallback(history, obs(6))[0])
        with patch("experiments.v3_track_recover.register_window",
                   return_value=(np.eye(4), dict(status="history"))) as fn:
            self.assertIsNone(fallback(history, obs(3))[0])
            self.assertEqual(fn.call_args.args[4].indices[0], 0)
            self.assertEqual([c.indices[0] for c in fn.call_args.args[0]], [1, 2])

    def test_locked_keyframe_and_common_support(self):
        packets = [(i*.1, i*.1, "") for i in range(40)]
        full = [dict(index=i, rgb_time=t, depth_time=t, T_wc=dump(np.eye(4)))
                for i, (t, _, _) in enumerate(packets[:-1])]
        base = [dict(r, T_wc="") if 6 <= i <= 8 else r for i, r in enumerate(full)]
        locked = lock_slots(packets, base, full)
        self.assertEqual([i for i, r in enumerate(locked) if not r["T_wc"]], [8])
        self.assertTrue(full[8]["T_wc"])
        rows = list(trajectories(packets, {i: np.eye(4) for i in range(37)}, dict(C0=base, R0=full), 40))
        self.assertEqual([r["references"] for r in rows], [34, 34, 0, 37, 34, 3])
        with self.assertRaises(ValueError):
            lock_slots(packets, base, full[1:])
