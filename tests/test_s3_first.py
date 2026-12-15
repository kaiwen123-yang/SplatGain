import csv
import json
from pathlib import Path
import unittest

from experiments.s3_table import COLUMNS,rows


ROOT = Path(__file__).resolve().parents[1]/"results/s3"


class FinalSummary(unittest.TestCase):
    def test_summary_matches_all_suites(self):
        with (ROOT/"summary.csv").open(encoding="utf8",newline="") as f:
            reader = csv.reader(f)
            self.assertEqual(next(reader),list(COLUMNS))
            n = 0
            for written,expected in zip(reader,rows(),strict=True):
                self.assertEqual(written,list(map(str,expected)))
                n += 1
        self.assertEqual(n,1974)

    def test_only_first_action_override_and_exact_baselines(self):
        for name,d in json.loads((ROOT/"first.json").read_bytes())["clips"].items():
            prior = json.loads((ROOT/f"live/{name}.json").read_bytes())["arms"]
            a = d["arms"]
            self.assertEqual(prior["keep"]["arrival"]["per_view"],a["keep"]["per_view"])
            for label,events in d["decisions"].items():
                first = prior["switch_"+label]["events"][2]["edit"]
                self.assertLessEqual(first["balance"],0.)
                self.assertEqual(events[0]["actions"],first["proposed"])
                self.assertEqual(events[0]["changed"],first["proposed"].count("6"))
                z,w = (a[p+"_"+label] for p in ("fixed","live"))
                self.assertEqual(z["per_view"][0],w["per_view"][0])
                self.assertEqual(z["per_view"][0],prior[label]["arrival"]["per_view"][0])
                for v in (z,w):
                    for key in ("10","5"):
                        self.assertEqual(sum(v["counts"][key]),sum(a["keep"]["counts"][key]))
