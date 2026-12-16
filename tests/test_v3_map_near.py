"""Near-plane leakage and denominator checks on the measured TUM controls."""
import csv
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.v3_map_near import bounded_field, leakage
from splatgain.real.sequence import Frame


class NearPlane(unittest.TestCase):
    def read(self, name):
        with (ROOT/"results"/"v3"/"opt"/"near"/name).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_thin_layer(self):
        k = np.array([[100., 0., 32.], [0., 100., 24.], [0., 0., 1.]])
        q = Frame("q", 0., k, np.eye(4), np.ones((48, 64, 3)), np.ones((48, 64)))
        centers = np.array([[2., 0., z] for z in (.04, .05, .055, .06, .061)])
        field = dict(ids=np.arange(5), center=centers, opacity_logit=np.ones(5)*2,
                     orientation=np.tile(np.eye(3), (5, 1, 1)), log_scale=np.full((5, 3), np.log(.05)),
                     rgb=np.ones((5, 3)))
        old = leakage(field, q)
        self.assertEqual(old["band6"], 2)
        self.assertEqual(old["outside6"], 2)
        self.assertGreater(old["alpha6"], .5)
        clipped = leakage(bounded_field(field, k, q.pose, q.size), q)
        self.assertEqual(clipped["band6"], 2)
        self.assertEqual(clipped["alpha6"], 0.)

    def test_same_scoring_population(self):
        rows = self.read("scores.csv")
        raw = {(r["case"], r["branch"], r["index"]): r for r in rows if r["renderer"] == "raw"}
        for r in rows:
            src = raw[r["case"], r["branch"], r["index"]]
            for name in ("status", "points", "all_rays", "edge_rays", "channels"):
                self.assertEqual(r[name], src[name])
            if r["status"] == "ok":
                self.assertEqual(int(r["all_rays"]), sum(int(r[k]) for k in (
                    "all_ok10", "all_near", "all_miss", "far")))
                if r["case"].startswith("3_long_") and r["renderer"] == "raw":
                    self.assertEqual(r["all_near"], r["all_rays"])

    def test_fr2_xyz_does_not_share_the_office_artifact(self):
        folder = ROOT/"results"/"v3"/"opt"/"fr2_near"
        with (folder/"scores.csv").open(encoding="utf-8") as f:
            scores = list(csv.DictReader(f))
        self.assertEqual(len(scores), 4*90*3*2)
        before = {(r["case"], r["branch"], r["index"]): r for r in scores if r["renderer"] == "raw"}
        for r in scores:
            original = before[r["case"], r["branch"], r["index"]]
            for key in ("all_rays", "all_ok2", "all_ok5", "all_ok10", "all_near", "all_miss"):
                self.assertEqual(original[key], r[key])
        with (folder/"checks.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self.assertEqual(int(r["raw_touch30"]), 0)

    def test_measured_off_axis(self):
        rows = self.read("checks.csv")
        fr3 = [r for r in rows if r["case"].startswith("3_long_")]
        self.assertEqual(len(fr3), 62*3*2)
        for r in fr3:
            self.assertEqual(int(r["anchor"]), 2)
            self.assertGreater(float(r["min_m"]), .30)
            self.assertEqual(r["raw_touch6"], r["raw_outside6"])
            self.assertGreater(float(r["raw_alpha6"]), .5)
            self.assertLess(float(r["bounded_alpha30"]), .5)


if __name__ == "__main__":
    unittest.main()
