"""Exercise online acceptance and resume without a GPU or raw files."""
import sys
import tempfile
import unittest
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.v3_map_live import history_digest, live, select
from splatgain.real.sequence import Frame
from splatgain.seedmap import SeedMap


def observation(i):
    k = np.array([[12., 0., 5.5], [0., 12., 5.5], [0., 0., 1.]])
    return Frame(str(i), float(i), k, np.eye(4), np.full((12, 12, 3), .4, np.float32),
                 np.ones((12, 12), np.float32))


class OnlineWrites(unittest.TestCase):
    def test_partial_validation_and_rejection(self):
        current = {"rgb": torch.zeros((1, 3)), "quat": torch.tensor([[1., 0., 0., 0.]])}
        proposed = dict(current, rgb=torch.ones((1, 3)))
        with patch("experiments.v3_map_live.cost", side_effect=[(.1, .2), (.1, .3), (.09, .18)]):
            result, beta, dg, dc = select(current, proposed, None)
        self.assertEqual(beta, .25)
        self.assertLess(dg, 0)
        self.assertLess(dc, 0)
        self.assertEqual(result["rgb"][0, 0], .25)
        with patch("experiments.v3_map_live.cost", side_effect=[(.1, .2), (.15, .1), (.15, .15)]):
            result, beta, dg, dc = select(current, proposed, None)
        self.assertEqual(beta, 0)
        self.assertIs(result, current)

    @patch("experiments.v3_map_live.stamp", perf_counter)
    def test_resume_preserves_ids(self):
        stream = [(i, observation(i) if i != 24 else None) for i in range(0, 80, 8)]
        key = history_digest(stream, 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            original = SeedMap.update
            def fail(model, frame):
                if frame.time == 56:
                    raise RuntimeError("simulated interruption")
                return original(model, frame)
            with patch.object(SeedMap, "update", fail):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    live(stream, 80, "L0", path/"a", 4, key)
            self.assertEqual(SeedMap.load(path/"a"/"arrival_39.npz").frames, 4)
            rows = live(stream, 80, "L0", path/"a", 4, key)
            self.assertEqual(sum(r["integrated"] for r in rows), 9)
            live(stream, 80, "L0", path/"b", 4, key)
            for name in ("arrival_39.npz", "arrival_79.npz", "final.npz"):
                self.assertEqual(SeedMap.load(path/"a"/name).fingerprint,
                                 SeedMap.load(path/"b"/name).fingerprint)
            with self.assertRaises(ValueError):
                live(stream, 80, "L0", path/"a", 6, history_digest(stream, 6))


if __name__ == "__main__":
    unittest.main()
