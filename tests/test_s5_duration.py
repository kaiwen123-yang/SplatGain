from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import unittest

from splatgain.expiry import active_codes

ROOT = Path(__file__).resolve().parents[1]/"results/s5"


class Duration(unittest.TestCase):
    def test_eligibility_is_causal(self):
        c = np.array([6,6,6,6,3,5,0])
        age = np.array([0,1,2,3,4,4,4])
        seen = np.array([0,0,1,2,3,4,2])
        for rule,want in (("age1",[6,0,0,0]),("age3",[6,6,6,0]),("seen",[6,6,0,0]),
                          ("seen2",[6,6,6,0]),("both",[6,6,0,0])):
            self.assertEqual(active_codes(c,age,seen,rule).tolist(),want+[3,5,0])
        with self.assertRaises(ValueError):
            active_codes(c,-age,seen,"age1")

    def test_persistent_states_and_terminal_clock(self):
        raw = (ROOT/"fits.json").read_bytes()
        old = json.loads((ROOT/"scores.json").read_bytes())["clips"]
        d = json.loads((ROOT/"duration.json").read_bytes())
        self.assertEqual(d["source"],sha256(raw).hexdigest())
        for n,v in d["clips"].items():
            self.assertEqual(len(v["arrival"]),85)
            for k,a in v["arrival"].items():
                self.assertEqual(a["inactive"][0],0)
                self.assertEqual(a["correct10"][-1],v["final"][k]["correct10"][-1])
                if k in old[n]["arrival"]:
                    self.assertEqual(a["total"],old[n]["arrival"][k]["total"])
                else:
                    source = k.split("_",1)[1]
                    self.assertEqual(a["correct10"][0],old[n]["arrival"][source]["correct10"][0])

    def test_locked_retry(self):
        r = json.loads((ROOT/"retry.json").read_bytes())
        d = json.loads((ROOT/"retry_scores.json").read_bytes())
        self.assertEqual(r["source"],sha256((ROOT/"fits.json").read_bytes()).hexdigest())
        self.assertEqual(d["source"],sha256((ROOT/"retry.json").read_bytes()).hexdigest())
        self.assertEqual(len(r["fits"]),90)
        for e in r["fits"]:
            self.assertNotIn(e["held"],e["train"])
        for name,c in d["clips"].items():
            self.assertEqual(len(c["arrival"]),91)
            for k,v in c["arrival"].items():
                self.assertEqual(sum(v["total"][:4]),sum(c["arrival"]["keep"]["total"][:4]))
                self.assertEqual(v["correct10"][-1],c["final"][k]["correct10"][-1])
