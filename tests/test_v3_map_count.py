"""Stable end-state thinning and rolling fr2 diagnostics."""
import csv
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.v3_map_count import select


class CountTest(unittest.TestCase):
    def test_uniform_and_support(self):
        counts = np.array([1, 1, 3, 2, 1, 1, 3, 4])
        for rule in ("uniform", "support"):
            for n in range(1, len(counts)+1):
                idx = select(counts, n, rule)
                self.assertEqual(len(np.unique(idx)), n)
                self.assertTrue(np.all(np.diff(idx) > 0))
                if rule == "support":
                    np.testing.assert_array_equal(np.sort(counts[idx]), np.sort(counts)[-n:])
        with self.assertRaises(ValueError):
            select(counts, len(counts)+1, "uniform")

    def test_fr2_replay(self):
        directory = ROOT/"results"/"v3"/"opt"/"fr2_live"
        with (directory/"live_scores.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 90*8)
        for r in rows:
            self.assertEqual(r["status"], "ok")
            self.assertEqual(int(r["channels"]), 640*480*3)
        with (directory/"live_events.csv").open(encoding="utf-8") as f:
            events = list(csv.DictReader(f))
        self.assertEqual(len(events), 4*452)
        self.assertEqual(sum(int(r["scheduled"]) for r in events), 4*91)

    def test_frozen_endpoints(self):
        d = ROOT/"results"/"v3"/"opt"
        for key in ("xyz", "desk", "2_xyz"):
            with (d/"count"/f"{key}_count.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            live = d/"fr2_live" if key == "2_xyz" else d
            with (live/"live_scores.csv").open(encoding="utf-8") as f:
                old = {(r["index"], r["branch"]): r for r in csv.DictReader(f) if r["case"] == key+"_C7"}
            self.assertEqual(len(rows)*8, len(old)*5)
            for r in rows:
                if r["branch"] in ("L0", "L5"):
                    ref = old[r["index"], r["branch"]+"_end"]
                    for k in ("points", "all_ok2", "all_ok5", "all_ok10", "all_near", "all_miss"):
                        self.assertEqual(r[k], ref[k])
                else:
                    self.assertEqual(r["points"], old[r["index"], "L0_end"]["points"])


if __name__ == "__main__":
    unittest.main()
