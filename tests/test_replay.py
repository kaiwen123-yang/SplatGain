"""Small, invented events exercise the same code used for the archive."""
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import replay_gofusion as replay


def event_bytes(xy, index=20):
    buf = io.BytesIO()
    np.savez(buf, xy=np.array(xy, dtype=np.int32), index=index)
    buf.seek(0)
    return buf


class ReplayTests(unittest.TestCase):
    def test_identical_quota_different_pixels(self):
        first = event_bytes([[1, 2], [8, 2], [20, 2]])
        second = event_bytes([[1, 2], [9, 2], [20, 2]])
        event = {"idx": 20, "n": 3, "selected": 2}
        real_load = np.load
        with patch.object(replay.np, "load",
                          side_effect=[real_load(first), real_load(second)]):
            overlap = replay.compare_events(Path("synthetic"), [event])
        self.assertEqual((overlap[0]["same_pixel"], overlap[0]["same_tile"]), (1, 2))

    def test_reject_bad_peaks(self):
        for xy in ([[0, 0], [7, 7]], [[640, 0]], [[0, -1]], [[1.2, 0]]):
            with self.subTest(xy=xy), self.assertRaises(ValueError):
                replay.peak_sets(np.array(xy), 1)

    def test_alignment_and_frame_pairing(self):
        rows = [dict(mode=m, frame=f, psnr=20, ssim=0.6, lpips=f / 100 + a)
                for m, a in zip(replay.MODES, (0.0, 0.1)) for f in (4, 9)]
        paired = replay.scores(rows[::-1], (4, 9))
        np.testing.assert_allclose(paired[:, :, 2], [[0.04, 0.09], [0.14, 0.19]])
        for invalid in (rows + rows[:1], rows[:-1], [dict(rows[0], frame=0)] + rows[1:],
                        [dict(rows[0], ssim=float("nan"))] + rows[1:]):
            with self.assertRaises(ValueError):
                replay.scores(invalid, (4, 9))

    def test_public_counts_and_metric_sign(self):
        snapshot = replay.read_json(replay.DEFAULT)
        for mode in replay.MODES:
            self.assertIn("office", replay.report(snapshot, mode))
        text = replay.report(snapshot)
        self.assertIn("exact pixel 42.36% | same tile 86.86%", text)
        self.assertIn("exact pixel 56.18% | same tile 91.70%", text)
        self.assertIn("-0.001419", text)
        snapshot["scenes"]["desk"]["runs"]["past"]["selected"] += 1
        with self.assertRaises(ValueError):
            replay.report(snapshot)
