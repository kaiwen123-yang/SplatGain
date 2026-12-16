"""Mechanism checks. No downloaded data or CUDA needed."""
import unittest
from pathlib import Path
import numpy as np

from experiments.v3_map_seed import aggregate, factorial, read


class SeedFactors(unittest.TestCase):
    def test_two_factors(self):
        initial = dict(ids=np.arange(2), value=np.array([1., 2.]))
        final = dict(ids=np.arange(3), value=np.array([3., 4., 5.]))
        variants = factorial(initial, final)
        for name, values in {"A": [1, 2], "B": [1, 2, 5], "U": [3, 4], "UB": [3, 4, 5]}.items():
            np.testing.assert_array_equal(variants[name]["value"], values)
        with self.assertRaises(ValueError):
            factorial(initial, dict(ids=np.array([1, 2, 0])))

    def test_tum_reproduction_and_ray_counts(self):
        folder = Path(__file__).resolve().parents[1]/"results"/"v3"
        current = read(folder/"opt"/"desk_supplied_factor.csv")
        recorded = {(r["index"], r["clock"]): r for r in read(folder/"tum"/"desk_supplied_scores.csv")}
        self.assertEqual(len(current), 14*6)
        for row in current:
            source = recorded[row["index"], "arrival"]
            self.assertEqual(int(row["repairs2"])-int(row["harms2"]),
                             int(row["all_ok2"])-int(source["all_ok2"]))
            self.assertEqual(int(row["made_near"])-int(row["removed_near"]),
                             int(row["all_near"])-int(source["all_near"]))
            if row["branch"] == "B":
                self.assertEqual(int(row["removed_near"]), 0)
            if row["branch"] not in ("A", "UB"):
                continue
            baseline = recorded[row["index"], "arrival" if row["branch"] == "A" else "final"]
            for k in ("points", "all_rays", "all_ok10", "all_ok5", "all_ok2", "all_near",
                      "all_miss", "edge_rays", "edge_ok2"):
                self.assertEqual(row[k], baseline[k])
        result = aggregate(current, ["branch"])
        self.assertEqual([r["rays"] for r in result], [3208480]*6)


if __name__ == "__main__":
    unittest.main()
