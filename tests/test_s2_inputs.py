import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SplitChecks(unittest.TestCase):
    def test_physical_groups(self):
        r = json.loads((ROOT/"results/s2/split.json").read_bytes())
        self.assertEqual(set(r["folds"]),{"vista","vista_new","vista_b3","bonn"})
        for k,v in r["folds"].items():
            self.assertEqual(set(v),set(r["folds"])-{k})
        groups = [set(r["folds"])]+[set(r[k]) for k in ("transfer","quality_only","confirmation","unopened")]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        self.assertEqual(len({a["manifest"] for a in r["clips"].values()}),6)
        self.assertEqual(sum(x["map"]["n"] for x in r["clips"].values()),132)
        self.assertEqual(sum(x["query"]["n"] for x in r["clips"].values()),44)
        self.assertEqual(len(r["clips"]["lobby"]["missing"]),4)

    def test_preparation(self):
        r = json.loads((ROOT/"results/s2/split.json").read_bytes())["office"]
        self.assertEqual(r["role"],"map")
        self.assertEqual(r["count"],36)
        accepted = [a for a in r["attempts"] if a["accepted"]]
        self.assertEqual(accepted,[r["attempts"][-1]])
        self.assertLess(r["bytes"],accepted[0]["size"])
        self.assertLessEqual(accepted[0]["size"],16_000_000)
        self.assertEqual(accepted[0]["missing"],[])
