from hashlib import sha256
from pathlib import Path
import unittest
import json
import csv
import numpy as np
from experiments.s5_table import TRACKED,ROOMS,rows,COLUMNS

ROOT = Path(__file__).resolve().parents[1]/"results/s5"


class Live(unittest.TestCase):
    def test_reconstructed_and_paired_data(self):
        for n in ROOMS:
            main = json.loads((ROOT/f"timing/{n}.json").read_bytes())["arms"]
            ref = main["keep"]
            for part in TRACKED:
                doc = json.loads((ROOT/f"{part}/{n}.json").read_bytes())
                self.assertEqual(len(doc["arms"]),7 if part in ("timing","confirm") else 13)
                self.assertEqual(doc["arms"]["keep"]["states"],ref["states"])
                for k,r in doc["arms"].items():
                    self.assertEqual(r["cohorts"],ref["cohorts"])
                    self.assertEqual(r["centres"],ref["centres"])
                    self.assertEqual(r["arrival"]["per_view"][-1],r["final"]["per_view"][-1])
                    for c in ("arrival","final"):
                        for tol in ("10","5"):
                            m = np.asarray(r[c]["paired"][tol])
                            np.testing.assert_array_equal(m.sum(0),r[c]["counts"][tol])
                            np.testing.assert_array_equal(m.sum(1),ref[c]["counts"][tol])
                    if k not in ("keep","strong"):
                        self.assertEqual(r["retired"][0],0)
                        if r["policy"]["lifetime"]=="always":
                            self.assertEqual(sum(r["retired"]),0)
                        for field in ("selected","local","actions"):
                            self.assertEqual(len(r[field]),len(ref["states"]))
                        if "tiered" not in r["policy"]:
                            self.assertIn(part,("timing","replicas","lifetime","routing","long"))
                        if not r["policy"]["bounded"] and not r["policy"].get("tiered",False):
                            for s,x,y in zip(r["selected"],r["local"],r["actions"],strict=True):
                                self.assertTrue(all(i in s or a==b for i,(a,b) in enumerate(zip(x,y,strict=True))))
            for suite in ("timing","replicas"):
                a = json.loads((ROOT/f"{suite}/{n}.json").read_bytes())["arms"]
                for suffix in (("11",) if suite=="timing" else ("29","47")):
                    q = a["attention_"+suffix]
                    m = a["matched_"+suffix]
                    r = a["random_"+suffix]
                    self.assertEqual(q["selected"],m["selected"])
                    self.assertEqual(list(map(len,q["selected"])),list(map(len,r["selected"])))
                    self.assertEqual(q["expert"],r["expert"])
                    self.assertEqual(q["local"],r["local"])

    def test_coverage_and_consensus(self):
        raw = (ROOT/"gate.json").read_bytes()
        d = json.loads((ROOT/"coverage.json").read_bytes())
        self.assertEqual(d["gate"],sha256(raw).hexdigest())
        for n in ROOMS[:4]:
            audit = json.loads((ROOT/f"audit/{n}.json").read_bytes())
            self.assertEqual(len(audit["arms"]),24)
            for suite,h in audit["source"].items():
                self.assertEqual(sha256((ROOT/suite/(n+".json")).read_bytes()).hexdigest(),h)
            for c in ("arrival","final"):
                for m in audit["arms"].values():
                    z = m[c]
                    for source in ("sensor","scan"):
                        np.testing.assert_array_equal(z[source],np.add(z[source+"_common"],z[source+"_only"]))
                for record in d["clips"][n][c]["coverage"].values():
                    self.assertEqual(record[0],sum(record[1:4]))

    def test_temporal_and_safety_controls(self):
        for n in ROOMS:
            safe = json.loads((ROOT/f"safety/{n}.json").read_bytes())["arms"]
            tier = json.loads((ROOT/f"durable/{n}.json").read_bytes())["arms"]
            for s in ("11","29","47"):
                a = safe["safe_att_"+s]
                self.assertEqual(a["selected"],safe["safe_mlp_"+s]["selected"])
                self.assertEqual(a["selected"],safe["safe_wrong_"+s]["selected"])
                self.assertEqual(a["expert"],safe["safe_wrong_"+s]["expert"])
                for clock,tol in (("arrival","10"),("arrival","5"),("final","10")):
                    for label in ("tier_long_","tier_base_","tier_mlp_"):
                        self.assertGreater(tier[label+s][clock]["counts"][tol][1],tier["keep"][clock]["counts"][tol][1])

    def test_summary(self):
        with (ROOT/"summary.csv").open(encoding="utf8",newline="") as f:
            it = csv.reader(f)
            self.assertEqual(next(it),list(COLUMNS))
            count = 0
            for r,v in zip(it,rows(),strict=True):
                self.assertEqual(r,list(map(str,v)))
                count += 1
                self.assertLessEqual(int(r[9]),int(r[6]))
                self.assertLessEqual(int(r[6]),int(r[5]))
        self.assertEqual(count,5410)

    def test_every_deadline_has_matching_support(self):
        for n in ROOMS:
            for part in ("confirm","repeat"):
                doc = json.loads((ROOT/f"{part}/{n}.json").read_bytes())
                arms = (doc["arms"] if part=="confirm" else
                        json.loads((ROOT/f"durable/{n}.json").read_bytes())["arms"])
                self.assertEqual(doc["orders"][0],doc["orders"][1][::-1])
                for k,series in doc["deadlines"].items():
                    self.assertEqual(len(series),2)
                    for trial in series:
                        for period in ("100","150"):
                            result = trial[period]
                            np.testing.assert_array_equal(np.sum(result["per_view"],0),result["correct"])
                            for i,j in enumerate(result["latest"]):
                                self.assertTrue(-1<=j<=3*i+2)
                                if j==3*i+2:
                                    self.assertEqual(result["per_view"][i],arms[k]["arrival"]["per_view"][i][1:3])
