"""Reversible evidence, equal footprint budget, and stable reference geometry."""
from pathlib import Path
import csv
import sys
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from splatgain.v3b_map_surface import SurfaceVotes
from splatgain.seedmap import SeedMap
from splatgain.real.sequence import Frame


def view(t, z=1., x=0.):
    P = np.eye(4)
    P[0, 3] = x
    return Frame(str(t), float(t), np.array([[20., 0., 8.], [0., 20., 8.], [0., 0., 1.]]),
                 P, np.full((17, 17, 3), .5, np.float32), np.full((17, 17), z, np.float32))


class Surface(unittest.TestCase):
    def test_reversible_on_later_support(self):
        base = SeedMap()
        base.update(view(1))
        vote = SurfaceVotes()
        vote.observe(base, view(1))
        for t, x in ((2, .06), (3, .06), (4, .12)):
            frame = view(t, 2., x)
            base.update(frame)
            seen = vote.observe(base, frame)
            self.assertEqual(seen, t != 3)
        old = base.fingerprint
        fields, stat = vote.publish(base)
        self.assertEqual(base.fingerprint, old)
        self.assertGreater(stat["altered"], 0)
        i = 8*17+8
        s = fields["target"].field.log_scale[i, 0]
        self.assertLess(s, base.field.log_scale[i, 0])
        torch.testing.assert_close(fields["base"].field.center, fields["target"].field.center)
        frame = view(5, 1., 0.)
        base.update(frame)
        with self.assertRaises(ValueError):
            vote.publish(base)
        vote.observe(base, frame)
        self.assertGreater(vote.publish(base)[0]["target"].field.log_scale[i, 0], s)

    def test_budget_check(self):
        folder = ROOT/"results"/"v3b"/"map"/"surface"
        with (folder/"area.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertLess(float(r["relative_error"]), 1.e-6)
            self.assertGreater(int(r["altered"]), 0)
            self.assertLess(int(r["altered"]), int(r["points"]))


if __name__ == "__main__":
    unittest.main()
