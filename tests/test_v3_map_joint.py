"""Prevent mismatched RGB denominators or silent loss between evaluation paths."""
from pathlib import Path
import csv
import unittest


class JointMetrics(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]/"results"/"v3"

    def read(self, path):
        with (self.root/path).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_tum_binding(self):
        bench = {(r["sequence"], r["arm"], r["index"]): r for r in self.read("bench/queries.csv")}
        compare = dict(channels="channels", valid="all_rays", edge="edge_rays",
                       near="all_near", far="far", miss="all_miss", ok2="all_ok2",
                       ok5="all_ok5", ok10="all_ok10", hit="hit", edge2="edge_ok2",
                       edge5="edge_ok5", edge10="edge_ok10", points="points")
        usable = 0
        for r in self.read("opt/live_scores.csv"):
            if r["branch"] != "L0_end":
                continue
            scene, arm = r["case"].split("_")
            reference = bench[f"rgbd_dataset_freiburg1_{scene}", arm, r["index"]]
            for key, name in compare.items():
                self.assertEqual(reference[key], r[name])
            self.assertLess(abs(float(r["sse"])-float(reference["sse"])), 1.e-3)
            self.assertAlmostEqual(float(r["abs_depth_m"]), float(reference["l1_sum_m"]), places=6)
            usable += 1
        self.assertEqual(usable, 66)

    def test_recovered_poses_survive_rescoring(self):
        benchmark = self.read("opt/livebench/views.csv")
        self.assertEqual(len(benchmark), 288)
        live = {(r["case"], r["branch"], r["index"]): r
                for r in self.read("opt/extension/live_scores.csv")}
        for actual in benchmark:
            scene, arm, mode = actual["arm"].rsplit("_", 2)
            old = live[scene, arm+"_end", actual["index"]]
            self.assertEqual(actual["valid"], old["all_rays"])
            self.assertEqual(actual["channels"], old["channels"])
            self.assertEqual(actual["points"], old["points"])
            self.assertNotEqual(actual["lpips_squeeze"], "")
            if mode == "raw":
                for key in ("ok2", "ok5", "ok10", "near", "miss"):
                    self.assertEqual(actual[key], old["all_"+key])
                self.assertAlmostEqual(float(actual["l1_sum_m"]), float(old["abs_depth_m"]), places=6)

    def test_extension(self):
        trials = self.read("opt/extension/live_events.csv")
        results = self.read("opt/extension/live_scores.csv")
        self.assertEqual(len(trials), 988)
        self.assertEqual(len(results), 384)
        for r in results:
            self.assertEqual(r["status"], "ok")
            self.assertEqual(int(r["channels"]), 640*480*3)
            self.assertEqual(int(r["all_rays"]), int(r["all_miss"])+int(r["hit"]))
            self.assertEqual(int(r["all_rays"]), sum(int(r[k]) for k in (
                "all_ok10", "all_near", "all_miss", "far")))


if __name__ == "__main__":
    unittest.main()
