import csv
import json
from hashlib import sha256
from pathlib import Path
import unittest
from experiments.s4_table import COLUMNS,rows


class Summary(unittest.TestCase):
    def test_intervention_counts(self):
        root = Path(__file__).resolve().parents[1]/"results/s4"
        raw = (root/"fits.json").read_bytes()
        report = json.loads((root/"margins.json").read_bytes())
        self.assertEqual(report["source"],sha256(raw).hexdigest())
        clips = json.loads(raw)["clips"]
        self.assertEqual(report["active"],3*sum(v["active"] for v in clips.values()))
        for tag,stats in report["routes"].items():
            changed = 0
            for r in clips.values():
                for e in r["events"]:
                    c = e["choices"]
                    for s in (11,29,47):
                        changed += sum(i!=j for i,j in zip(c[f"physical_{s}"],c[f"cut_{tag}_{s}"],strict=True))
            self.assertEqual(changed,stats["changed"])
            self.assertLessEqual(stats["below_005"],changed)

    def test_every_row_is_reproducible(self):
        p = Path(__file__).resolve().parents[1]/"results/s4/summary.csv"
        with p.open(encoding="utf8",newline="") as f:
            it = csv.reader(f)
            self.assertEqual(next(it),list(COLUMNS))
            keys = set()
            for r,v in zip(it,rows(),strict=True):
                self.assertEqual(r,list(map(str,v)))
                key = (*r[:5],*r[16:18])
                self.assertNotIn(key,keys)
                keys.add(key)
                self.assertGreaterEqual(int(r[5]),int(r[6]))
                self.assertGreaterEqual(int(r[6]),int(r[9]))
        self.assertEqual(len(keys),2596)
