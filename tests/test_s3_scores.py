from hashlib import sha256
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]/"results/s3"


class Scores(unittest.TestCase):
    def test_records(self):
        control = {}
        for name,count in (("fits",84),("budget",64),("soft",21)):
            choices = (ROOT/(name+".json")).read_bytes()
            result = json.loads((ROOT/(name+"_scores.json")).read_bytes())
            self.assertEqual(result["source"],sha256(choices).hexdigest())
            for room,clip in json.loads(choices)["clips"].items():
                r = result["clips"][room]
                self.assertEqual(r["manifest"],clip["manifest"])
                for scale in ("arrival","final"):
                    scores = r[scale]
                    self.assertEqual(len(scores),count)
                    base = scores["keep"]["total"]
                    for k in ("keep","geometry_aligned","wide"):
                        key = (room,scale,k)
                        self.assertEqual(control.setdefault(key,scores[k]),scores[k])
                    for k,v in scores.items():
                        a = v["total"]
                        self.assertEqual(sum(a[:4]),sum(base[:4]))
                        self.assertEqual(a[1]-base[1],a[5]-a[6])
                        self.assertEqual(sum(v["correct10"]),a[1])
                        self.assertEqual(v["correct10"][-1],r["final"][k]["correct10"][-1])

    def test_tight_budget_gain_and_tradeoff(self):
        data = json.loads((ROOT/"budget_scores.json").read_bytes())
        for n,r in data["clips"].items():
            for k in ("coupled","mlp"):
                for seed in (11,29,47):
                    key = f"r25_{k}_{seed}"
                    for clock,j in (("arrival",1),("arrival",4),("final",1)):
                        a = r[clock]
                        self.assertGreater(a[key]["total"][j],a["keep"]["total"][j])
            if n=="bonn":
                for seed in (11,29,47):
                    a = r["arrival"]
                    self.assertLess(a[f"coupled_{seed}"]["total"][1],a["keep"]["total"][1])
