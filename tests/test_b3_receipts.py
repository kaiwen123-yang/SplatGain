"""Regression checks using only the public B3 receipts."""
import csv
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.b3_report import BASE, SCENES, collect, read


class ReceiptChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = collect()
        cls.data = read(BASE/"quality.json")

    def test_published_tables_recompute(self):
        for name, n in (("quality", 396), ("resources", 96), ("contrasts", 32)):
            rows = self.report[name]
            self.assertEqual(len(rows), n)
            with (BASE/f"{name}.csv").open(encoding="utf8", newline="") as f:
                published = list(csv.DictReader(f))
            self.assertEqual(len(published), n)
            for row, ref in zip(rows, published):
                self.assertEqual(set(row), set(ref))
                for k, v in row.items():
                    if isinstance(v, float):
                        self.assertAlmostEqual(v, float(ref[k]), places=9)
                    else:
                        self.assertEqual(str(v), ref[k])

    def test_same_base_and_singleton_groups(self):
        for scene in SCENES:
            arms = self.data[scene]
            self.assertEqual(len(arms), 11)
            def hashes(name):
                return [e["after"] for e in arms[name]["committed"]]
            self.assertEqual(hashes("b1"), hashes("tiled_b1"))
            if scene != "bonn":
                self.assertEqual(hashes("b3_views"), hashes("b3_grouped"))

    def test_signed_counts_and_gate(self):
        counts = {(r["scene"],r["method"]): r["net"] for r in self.report["quality"]
                  if r["region"] == "full" and r["tolerance_cm"] == 10}
        for method, expected in (("b3_risk", [79, 2043, -37, 254]), ("b3_raw", [6, 2019, 8, 256])):
            self.assertEqual([counts[(s, method)] for s in SCENES], expected)
            for r in self.report["resources"]:
                if r["method"] == method:
                    self.assertEqual(r["all_passed"], r["control"] == "b1")


if __name__ == "__main__":
    unittest.main()
