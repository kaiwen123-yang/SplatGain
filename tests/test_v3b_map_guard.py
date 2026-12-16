"""Independent history review of sensor edits. No dataset needed."""
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from splatgain.v3b_map_guard import review
from splatgain.seedmap import SeedMap
from splatgain.real.sequence import Frame
from splatgain.anisotropic import Gaussians


def view(i):
    K = np.array([[20., 0., 3.], [0., 20., 3.], [0., 0., 1.]])
    return Frame(str(i), float(i), K, np.eye(4), np.full((7, 7, 3), .25, np.float32),
                 np.ones((7, 7), np.float32))


def rows(model, idx):
    branch = copy(model)
    values = {k: x[idx].clone() for k, x in vars(model.field).items()}
    values["ids"] = torch.arange(len(idx))
    branch.field = Gaussians(**values)
    branch.counts = model.counts[idx]
    return branch


class Review(unittest.TestCase):
    def setUp(self):
        self.a = SeedMap()
        self.a.update(view(4))
        self.views = [view(1), view(2), view(3)]

    def test_local_rollback(self):
        self.a.field.rgb[23] = .45
        b = rows(self.a, list(range(49)))
        b.field.rgb[23] = .28
        b.field.rgb[24] = .96
        b.field.center[25, 2] += .08
        snapshot = self.a.fingerprint
        out, gather, stats = review(self.a, b, None, self.views, touched=torch.tensor([23, 24, 25]))
        self.assertEqual(self.a.fingerprint, snapshot)
        self.assertEqual(stats["accepted"], 1)
        self.assertEqual(stats["reverted"], 2)
        self.assertEqual(gather.tolist(), list(range(49)))
        torch.testing.assert_close(out.field.rgb[23], b.field.rgb[23])
        torch.testing.assert_close(out.field.rgb[24], self.a.field.rgb[24])
        torch.testing.assert_close(out.field.center[25], self.a.field.center[25])

    def test_topology_and_occlusion(self):
        self.a.field.center[24, 2] = .7
        self.a.field.center[25, 2] = 1.3
        order = [i for i in range(49) if i not in (24, 25)]+[23]
        b = rows(self.a, order)
        out, origin, stats = review(self.a, b, order, self.views)
        self.assertEqual(stats["approved_split"], 1)
        self.assertEqual(stats["approved_drop"], 1)
        self.assertEqual(len(out.counts), 49)
        self.assertEqual(origin.tolist(), [i for i in range(49) if i != 24]+[23])
        for f in self.views:
            f.depth[3, 2] = 0
        _, _, stats = review(self.a, b, order, self.views)
        self.assertEqual(stats["approved_drop"], 0)

    def test_no_history_stale_and_leakage(self):
        b = rows(self.a, list(range(48)))
        out, _, stats = review(self.a, b, np.arange(48), [])
        self.assertIs(out, self.a)
        self.assertEqual(stats["unsupported"], 1)
        with self.assertRaises(ValueError):
            review(self.a, b, np.arange(48), self.views[::-1])
        with self.assertRaises(ValueError):
            review(self.a, b, np.arange(48), [replace(view(0), mask=np.ones((7, 7), bool))])
        b.last_time += 1
        with self.assertRaises(ValueError):
            review(self.a, b, np.arange(48), self.views)


if __name__ == "__main__":
    unittest.main()
