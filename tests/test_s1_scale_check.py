"""Independent image shift, depth ratio and identical support tests."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.s1_scale_check import GRID, direction, pairs
from splatgain.real.sequence import Frame


def plane(shift=0., tx=0., tz=0., depth=2.):
    k = np.array([[8., 0., 15.5], [0., 8., 7.5], [0., 0., 1.]])
    pose = np.eye(4)
    pose[:3, 3] = [tx, 0., tz]
    rgb = np.repeat((np.arange(32)[None, :, None]+shift)/40., 16, axis=0)
    return Frame("x", 0., k, pose, np.repeat(rgb, 3, axis=-1), np.full((16, 32), depth))


class ScaleChecks(unittest.TestCase):
    def test_known_horizontal_parallax(self):
        # At z=2 and fx=8 a motion of 0.25*2 m gives 2 pixels of parallax.
        a, b = plane(), plane(shift=2., tx=2.)
        for source, target in ((a,b), (b,a)):
            info = direction(source, target, scales=[0., .25, 1.], stride=1)
            rgb, depth = info["errors"].mean(axis=1)[:, :2].T
            np.testing.assert_allclose(rgb, [2*255/40, 0., 6*255/40], atol=1.e-10)
            np.testing.assert_allclose(depth, 0.)

    def test_known_axial_motion(self):
        info = direction(plane(), plane(tz=1., depth=1.75), scales=[0., .25, 1.])
        np.testing.assert_allclose(info["errors"].mean(axis=1)[:, 1], [250., 0., 750.], atol=1.e-9)

    def test_intersection_is_not_per_hypothesis(self):
        a, b = plane(), plane(shift=2., tx=2.)
        b = replace(b, depth=b.depth.copy())
        b.depth[:, 10:12] = 0.
        info = direction(a, b, scales=[0., .25, 1.], stride=1)
        reverse = direction(a, b, scales=[1., .25, 0.], stride=1)
        self.assertLess(info["common"], min(info["individual"]))
        self.assertEqual(info["support_hash"], reverse["support_hash"])
        np.testing.assert_array_equal(info["errors"], reverse["errors"][::-1])

    def test_different_frame_pairs_and_pooled_support(self):
        result = json.loads((ROOT/"results/s1/scale_check.json").read_text())
        self.assertEqual(result["grid"], GRID.tolist())
        for clip in result["clips"].values():
            records = clip["pairs"]
            ids = [k for row in records for k in row["ids"]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(set(ids), set(clip["inputs"]))
            self.assertEqual(len(records), len(pairs(len(ids))))
            full = clip["pooled"]["full"]
            self.assertEqual(full["n"], sum(r["scores"]["n"] for r in records))
            for a,b in (("short", "long"), ("center", "outer")):
                self.assertEqual(full["n"], clip["pooled"][a]["n"]+clip["pooled"][b]["n"])
            for metric in ("rgb_mae_255", "depth_mae_mm", "depth_clipped_mae_mm", "depth_inlier_5cm"):
                pooled = np.average([r["scores"][metric]["values"] for r in records], axis=0,
                                    weights=[r["scores"]["n"] for r in records])
                np.testing.assert_allclose(full[metric]["values"], pooled, atol=1.e-9)


if __name__ == "__main__":
    unittest.main()
