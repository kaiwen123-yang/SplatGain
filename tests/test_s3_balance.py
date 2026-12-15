from hashlib import sha256
import json
from pathlib import Path
import unittest

from splatgain.footprint import balanced


class Balance(unittest.TestCase):
    def test_exposure_and_zero(self):
        self.assertEqual(balanced([4,0]+[0]*6,[0,6]+[0]*6),0)
        self.assertGreater(balanced([4,0]+[0]*6,[0,5]+[0]*6),0)
        self.assertLess(balanced([2,0]+[0]*6,[0,5]+[0]*6),0)
        with self.assertRaises(ValueError):
            balanced([1]*8,[-1]*8)

    def test_switch_and_aggregate(self):
        path = Path(__file__).resolve().parents[1]/"results/s3"
        src = (path/"balance.json").read_bytes()
        choices = json.loads(src)
        self.assertEqual(choices["source"],[sha256((path/(n+".json")).read_bytes()).hexdigest()
                                           for n in ("fits","budget")])
        base = json.loads((path/"fits.json").read_bytes())
        scores = json.loads((path/"balance_scores.json").read_bytes())
        self.assertEqual(scores["source"],sha256(src).hexdigest())
        for name,clip in choices["clips"].items():
            for row,ref in zip(clip["events"],base["clips"][name]["events"],strict=True):
                for k,v in row["choices"].items():
                    if k.startswith("switch_"):
                        old = ref["choices"][k[7:]]
                        self.assertEqual(v,old if row["balance"]>0 else old.replace("6","0"))
            for clock in ("arrival","final"):
                r = scores["clips"][name][clock]
                self.assertEqual(len(r),39)
                for k,row in r.items():
                    a = row["total"]
                    self.assertEqual(a[1]-r["keep"]["total"][1],a[5]-a[6])
                    self.assertEqual(a[1],sum(row["correct10"]))
                    if k.startswith(("switch_coupled_","switch_mlp_")):
                        if (name,clock,k)==("bonn","final","switch_mlp_mean_47"):
                            self.assertEqual(a[1]-r["keep"]["total"][1],-605)
                        else:
                            self.assertGreater(a[1],r["keep"]["total"][1])
                        if clock=="arrival":
                            self.assertGreater(a[4],r["keep"]["total"][4])
