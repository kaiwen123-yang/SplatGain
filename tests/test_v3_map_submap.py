"""Stable IDs and submap activation after anchor replay."""
import csv
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.v3_map_submap import memberships


class Submaps(unittest.TestCase):
    def test_noncompact_support(self):
        data = dict(uid=np.array([100, 6, 5, 91]),
                    submap=np.array([1, 2, 3, 1]),
                    support_ids=np.array([100, 91, 6, 5]),
                    anchor=np.array([8, 16]), indptr=np.array([0, 2, 4]))
        mask = memberships(data)
        np.testing.assert_array_equal(mask["D7A"], [False, True, True, False])
        np.testing.assert_array_equal(mask["D7S"], [True, False, True, True])
        data["support_ids"][0] = 777
        with self.assertRaises(ValueError):
            memberships(data)
        data["uid"][1] = 100
        with self.assertRaises(ValueError):
            memberships(data)

    def test_fixed_shape(self):
        result = ROOT/"results"/"v3"/"opt"/"submaps"
        def read(name):
            with (result/name).open(encoding="utf-8") as f:
                return list(csv.DictReader(f))
        for scene in ("desk", "xyz", "desk2", "room"):
            summary = read(scene+"_submap_summary.csv")
            self.assertEqual(len(summary), 4)
            self.assertEqual(len({r["mean_points"] for r in summary}), 1)
            self.assertEqual(len({r["rays"] for r in summary}), 1)
            for record in read(scene+"_submap_policy.csv"):
                self.assertLess(int(record["active"]), int(record["count"]))
                self.assertLessEqual(int(record["changed"]), int(record["active"]))
                self.assertEqual(len(record["groups"].split()), 2)
                self.assertNotEqual(record["old"], record["new"])


if __name__ == "__main__":
    unittest.main()
