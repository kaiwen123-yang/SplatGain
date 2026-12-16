"""Coverage attribution and validation of measured D0/D5 comparisons."""
from pathlib import Path
import csv
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.v3_map_support import compare


class HitComparison(unittest.TestCase):
    def test_missing_and_outlier(self):
        a = np.array([1., 1.5, 0., 0., 1.01])
        b = np.array([0., 1., 2., 0., 0.])
        z = np.array([1., 1., 2., 2., 0.])
        row = compare(a, b, z)
        self.assertEqual([row[k] for k in ("rays", "common", "lost", "found", "missing_both")],
                         [4, 1, 1, 1, 1])
        self.assertEqual(row["before_l1_m"], .5)
        self.assertEqual(row["after_l1_m"], 0.)
        self.assertEqual(row["missed1_before_m"], 2.5)
        self.assertEqual(row["missed1_after_m"], 2.)

    def test_primary_split_conservation(self):
        folder = ROOT/"results"/"v3"/"opt"
        def read(path):
            with path.open(encoding="utf-8") as f:
                return list(csv.DictReader(f))
        anchors = {}
        for path in (folder, folder/"extension"):
            rows = read(path/"refit_scores.csv")
            anchors.update({(r["case"], r["branch"], r["index"]): r for r in rows})
        audit = read(folder/"extension"/"common.csv")
        self.assertEqual(len(audit), 162)
        for row in audit:
            key = row["scene"]+"_"+row["track"]
            a, b = [anchors[key, arm, row["index"]] for arm in ("D0_k0", "D5_k32")]
            self.assertEqual(a["all_rays"], row["rays"])
            self.assertEqual(int(a["hit"]), int(row["common"])+int(row["lost"]))
            self.assertEqual(int(b["hit"]), int(row["common"])+int(row["found"]))
            for side, change, original in (("before", "lost", a), ("after", "found", b)):
                self.assertEqual(int(original["all_ok2"]), int(row[side+"_ok2"])+int(row[change+"_ok2"]))
                self.assertAlmostEqual(float(original["abs_depth_m"])+int(original["all_miss"]),
                                       float(row["missed1_"+side+"_m"]), places=6)


if __name__ == "__main__":
    unittest.main()
