"""Analytic projection and published diagnostic checks, no GPU needed."""
import csv
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.v3_map_projection import bounded_field
from splatgain.tiled import project


class ProjectionTest(unittest.TestCase):
    def test_off_axis_only(self):
        # Non-identity camera, principal point off centre, and both signs.
        T = np.array([[0., -1., 0., .4], [1., 0., 0., .2], [0., 0., 1., -.1], [0., 0., 0., 1.]])
        p = np.array([[0., 0., 1.], [2., -3., .06], [-2., 3., .07]])
        u = p @ T[:3, :3].T+T[:3, 3]
        field = dict(center=u, ids=np.arange(3), orientation=np.tile(np.eye(3), (3, 1, 1)),
                     opacity_logit=np.ones(3), log_scale=np.full((3, 3), np.log(.02)), rgb=np.ones_like(u))
        K = np.array([[100., 0., 45.5], [0., 95., 42.5], [0., 0., 1.]])
        clipped = bounded_field(field, K, T, (80, 100))
        raw = project(field, K, T)[0]
        fixed = project(clipped, K, T)[0]
        np.testing.assert_array_equal(raw[:, :3], fixed[:, :3])
        np.testing.assert_array_equal(raw[0], fixed[0])
        np.testing.assert_array_equal(field["orientation"], np.tile(np.eye(3), (3, 1, 1)))
        for i, dx, dy in ((1, 69., -55.), (2, -61., 49.)):
            J = np.array([[100., 0., -dx], [0., 95., -dy]])/p[i, 2]
            cov = (.02**2)*(J @ J.T)+np.eye(2)*.09
            np.testing.assert_allclose(fixed[i, 3:6], cov[[0, 0, 1], [0, 1, 1]], rtol=1.e-10)

    def test_same_raw_frozen_map(self):
        result = ROOT/"results"/"v3"/"opt"
        def read(filename):
            with (result/filename).open(encoding="utf-8") as f:
                return list(csv.DictReader(f))
        snapshots = {(r["case"], r["branch"], r["index"]): r for r in read("refit_scores.csv")}
        raw = [r for r in read("desk_supplied_projection.csv") if r["renderer"] == "raw"]
        self.assertEqual(len(raw), 70)
        for r in raw:
            old = snapshots["desk_supplied", r["branch"], r["index"]]
            for k in ("points", "all_rays", "all_ok2", "all_ok5", "all_ok10", "all_near", "all_miss"):
                self.assertEqual(old[k], r[k])
        for case in ("xyz_C7", "xyz_adjacent", "desk_C7", "desk_adjacent"):
            for r in read(case+"_alignment.csv"):
                if r["camera"] == "first":
                    old = snapshots[case, r["branch"], r["index"]]
                    self.assertEqual(old["all_ok2"], r["all_ok2"])


if __name__ == "__main__":
    unittest.main()
