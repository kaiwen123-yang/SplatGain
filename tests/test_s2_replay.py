from hashlib import sha256
import json
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"results"


class ReplayChecks(unittest.TestCase):
    def test_decision_and_scoring_receipts(self):
        data = json.loads((ROOT/"s2/replay.json").read_bytes())
        office = json.loads((ROOT/"s2/office.json").read_bytes())
        raw = (ROOT/"s2/decisions.json").read_bytes()
        self.assertEqual(data["decisions"],sha256(raw).hexdigest())
        self.assertEqual(office["decisions"],data["decisions"])
        self.assertEqual(office["office"]["role"],"query")
        self.assertEqual(office["office"]["count"],18)
        before = json.loads((ROOT/"s2/split.json").read_bytes())
        self.assertEqual(before["office"]["attempts"],office["office"]["attempts"])
        self.assertEqual(office["office"]["attempts"][-1]["size"],
                         before["office"]["bytes"]+office["office"]["bytes"])
        baseline = json.loads((ROOT/"s1/lattice/fixed3072.json").read_bytes())["clips"]
        for name,c in data["clips"].items():
            plans = json.loads(raw)["clips"][name]
            self.assertEqual(c["manifest"],plans["manifest"])
            self.assertEqual(len(c["arrival"]),31)
            for key,r in c["arrival"].items():
                self.assertEqual(c["final"][key]["code_hash"],r["code_hash"])
                self.assertEqual(c["final"][key]["correct10"][-1],r["correct10"][-1])
                self.assertTrue(all(0<=ch.get(key,0)<=e["n"] for ch,e in zip(c["changed"],plans["events"],strict=True)))
            for stage in ("arrival","final"):
                keep = c[stage]["keep"]["total"]
                if name in baseline:
                    expected = baseline[name]["prefix" if stage=="arrival" else stage]
                    self.assertEqual(keep[:4],expected["counts"]["10"])
                    self.assertEqual(keep[4],expected["counts"]["5"][1])
                for v in c[stage].values():
                    n = v["total"]
                    self.assertEqual(sum(keep[:4]),sum(n[:4]))
                    self.assertEqual(sum(v["correct10"]),n[1])
                    self.assertEqual(n[1]-keep[1],n[5]-n[6])
                    self.assertTrue(np.isfinite(v["psnr_db"]))

    def test_office_decision(self):
        d = json.loads((ROOT/"s2/replay.json").read_bytes())["clips"]["office"]["arrival"]
        score = d["coupled_joint_11"]["total"]
        self.assertEqual(score[1]-d["keep"]["total"][1],-29714)
        self.assertLess(score[1],d["mlp_joint_11"]["total"][1])
        self.assertLess(score[8],0)
