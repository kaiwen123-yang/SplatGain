from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.s9_report import save
from experiments.v3_track import dump
from experiments.v3_track_queue import stage, verify


class Restart(unittest.TestCase):
    def test_failed_attempt_kept_and_single_publish(self):
        packets = [(1., 1., ""), (2., 2., "")]
        rows = [dict(index=i, rgb_time=t, depth_time=t, T_wc=dump(np.eye(4))) for i, (t, _, _) in enumerate(packets)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("rgb.txt", "depth.txt", "groundtruth.txt"):
                (root/name).write_text("sample")
            save(root/"track.csv", rows)
            folder = root/"out"
            called = []

            def fake(scene, data, source, arm, scratch):
                called.append(scratch)
                if len(called) == 1:
                    raise OSError("simulated transient read failure")
                (scratch/arm).mkdir()
                save(scratch/arm/"track.csv", rows)
                save(scratch/arm/"events.csv", [dict(index=0)])
                save(scratch/arm/"metrics.csv", [dict(arm="C3", attempted=2, accepted=2)])

            args = ("fixture", root, packets, root, folder, "C3", 1)
            with patch("experiments.v3_track_queue.launch", side_effect=fake):
                self.assertEqual(stage(*args, False)["attempts"], 2)
                self.assertEqual(stage(*args, False)["state"], "resumed")
                self.assertEqual(stage(*args, True)["state"], "audited")
                self.assertEqual(len(called), 2)
                self.assertTrue((called[0]/"failure.txt").exists())
                (root/"rgb.txt").write_text("changed")
                with self.assertRaises(ValueError):
                    stage(*args, False)
                (root/"rgb.txt").write_text("sample")
                with (folder/"C3"/"events.csv").open("a") as f:
                    f.write("8\n")
                with self.assertRaises(ValueError):
                    verify(folder/"C3", packets, "C3")
