import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.v3_track import dump, metrics
from experiments.v3_track_common import compare
from splatgain.odometry import motion


class MissingOrigin(unittest.TestCase):
    def test_never_synthesize_groundtruth(self):
        raw = [motion([.1*i, .001*i*i, .2*i], [0., 0., .04*i]) for i in range(8)]
        origin = motion([.3, .4, .1], [0., .1, .2])
        truth = {i: origin @ raw[i] for i in range(2, 8)}
        rows = [dict(index=i, rgb_time=i, T_wc=dump(T)) for i, T in enumerate(raw)]
        with patch("experiments.v3_track.poses", return_value=truth):
            result = metrics(Path("."), rows, "fixture")
        self.assertEqual(result["accepted"], 8)
        self.assertEqual(result["references"], 6)
        self.assertLess(result["first_rmse_m"], 1.e-12)
        self.assertLess(result["first_rmse_deg"], 1.e-6)
        left = dict(enumerate(raw))
        right = dict(left)
        del right[4]
        runs = list(compare(truth, {"left": left, "right": right}, 8))
        self.assertEqual([r["first_index"] for r in runs], [2]*4)
        self.assertEqual([r["matched"] for r in runs], [6, 5, 5, 5])
        self.assertEqual([r["accepted"] for r in runs], [8, 8, 7, 7])
