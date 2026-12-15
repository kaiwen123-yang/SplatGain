import json
from pathlib import Path
import unittest
from splatgain.footprint import opening


class Margin(unittest.TestCase):
    def test_zero_and_scaled_margin(self):
        z = [0]*8
        self.assertFalse(opening(z,z)[0])
        self.assertFalse(opening([19,21]+z[2:],z)[0])
        self.assertTrue(opening([48,52]+z[2:],z)[0])
        self.assertTrue(opening([480,520]+z[2:],z)[0])
        with self.assertRaises(ValueError):
            opening(z,z,-.2)

    def test_only_one_room_changes(self):
        folder = Path(__file__).resolve().parents[1]/"results/s3"
        intervention = json.loads((folder/"first.json").read_bytes())["clips"]
        for n in ("bonn","vista","vista_new","vista_b3","meeting"):
            original = json.loads((folder/f"live/{n}.json").read_bytes())
            updated = json.loads((folder/f"margin/{n}.json").read_bytes())
            self.assertEqual(original["manifest"],updated["manifest"])
            self.assertEqual(len(updated["arms"]),7)
            for k,v in updated["arms"].items():
                old = original["arms"][k if k=="keep" else "switch_"+k]
                if k!="keep":
                    e = v["first"]
                    self.assertEqual(e["allowed"],e["balance"]+.05*e["mass"]>0)
                    self.assertEqual(e["allowed"],n!="bonn")
                    self.assertEqual(v["changed"],n=="vista_new")
                if v["changed"]:
                    ref = intervention[n]["arms"]["live_"+k]
                    self.assertEqual(ref["per_view"],v["arrival"]["per_view"])
                else:
                    self.assertEqual(v["states"],[r["state"] for r in old["events"] if "edit" in r])
                    for t in ("arrival","final"):
                        self.assertEqual(v[t]["per_view"],old[t]["per_view"])
