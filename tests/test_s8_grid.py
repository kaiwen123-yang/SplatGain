from pathlib import Path
import tempfile
import csv
import unittest
import numpy as np

from experiments.s8_label_grid import phase_scores, winners
from experiments.s8_full_labels import prepare

ROOT = Path(__file__).resolve().parents[1]/"results/s8"


class Grid(unittest.TestCase):
    def test_ties_and_missing_support(self):
        self.assertEqual(winners(np.array([3,3,3,3])),0)
        self.assertEqual(winners(np.array([3,4,4,0])),6)
        z = np.ones((8,12))
        truth = z.copy()
        z[1::4,1::4] = 1.07
        z[1,1] = 0.
        truth[2,2] = np.nan
        table = phase_scores(z,truth)
        self.assertEqual(table[5],5)
        self.assertEqual(table[10],10)
        self.assertEqual(table.sum(),8*12*2-9)

    def test_archived_stability(self):
        def read(path):
            with path.open(encoding="utf8") as f:
                return list(csv.DictReader(f))
        old = {r["frozen"]:r for r in read(ROOT/"struct_labels.csv")}
        self.assertEqual(len(old),240)
        rows = [r for p in ROOT.glob("grid_*.csv") for r in read(p)]
        self.assertEqual(len(rows),216)
        different, conflicts = 0,0
        for x in rows:
            low = old[x["frozen"]]
            self.assertEqual(low["future"],"1")
            a,b = (winners(np.array([int(y[f"score{k}"]) for k in range(4)])) for y in (low,x))
            self.assertEqual(a,int(x["sampled"]))
            self.assertEqual(a,int(x["p5"]))
            self.assertEqual(b,int(x["full"]))
            different += a!=b
            conflicts += bool(a and b and not a&b)
        self.assertEqual((different,conflicts),(62,33))
        with tempfile.TemporaryDirectory() as tmp:
            prepare(ROOT,ROOT,Path(tmp))
            data = [r for f in (Path(tmp)/"labels").glob("*.csv") for r in read(f)]
            self.assertEqual(len(data),240)
            for r in data:
                self.assertAlmostEqual(sum(float(r[f"vote{i}"]) for i in range(4)),int(r["future"]))

    def test_fits_and_refresh(self):
        import json
        fits = json.loads((ROOT/"full_fits.json").read_bytes())
        self.assertEqual(len(fits["stats"]),45)
        for row in fits["stats"]:
            self.assertNotIn(row["held"],row["train"])
            self.assertEqual(len(set(row["train"])),4)
        with (ROOT/"full.csv").open(encoding="utf8") as s:
            original = {(r["frozen"],r["mode"],r["seed"]):r for r in csv.DictReader(s)}
        self.assertEqual(len(original),2880)
        matches = 0
        with (ROOT/"full_refresh.csv").open(encoding="utf8") as s:
            rows = list(csv.DictReader(s))
        self.assertEqual(len(rows),900)
        for r in rows:
            if r["mode"] not in ("standard","keep","analytic"):
                source = original[r["frozen"],r["mode"],r["seed"]]
                self.assertEqual(r["previous"],source["state"])
                self.assertEqual(r["action"],source["action"])
                matches += 1
        self.assertEqual(matches,720)
