"""Check all registered arms, frozen query supports and paired transition arithmetic."""
import json
import math
from pathlib import Path
import unittest

import numpy as np


class TransferChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads((Path(__file__).resolve().parents[1]/"results/s1/transfer.json").read_bytes())

    def test_registered_denominators(self):
        data = self.result
        self.assertEqual(data["registration"],"d68ed1d")
        self.assertEqual(set(data["arms"]),{"A","B","C","C_track"})
        self.assertEqual(len(data["inputs"]),18)
        self.assertEqual(len(data["diagnostics"]),18)
        self.assertEqual(data["tracking"]["tracked"],data["arms"]["C_track"]["commits"])
        expected = [r["query_hash"] for r in data["arms"]["B"]["prefix"]["views"]]
        self.assertEqual(len(set(expected)),6)
        for name,arm in data["arms"].items():
            self.assertEqual(len(arm["events"]),18)
            self.assertEqual(arm["commits"],sum(r["status"]=="committed" for r in arm["events"]))
            for f in arm["events"][1:]:
                if f["status"]=="committed":
                    self.assertLessEqual(f["added"],48 if name=="A" else 3072)
            for stage in ("prefix","final"):
                rows = arm[stage]["views"]
                self.assertEqual([r["query_hash"] for r in rows],expected)
                self.assertAlmostEqual(arm[stage]["psnr_db"],-10*math.log10(
                    sum(r["sse"] for r in rows)/sum(r["channels"] for r in rows)))

    def test_reconstruct_paired_counts(self):
        data = self.result
        signs = []
        for stage in ("prefix","final"):
            for new,old in (("C","B"),("C_track","C")):
                left,right = (data["arms"][k][stage] for k in (old,new))
                for cm in ("10","5"):
                    regions = data["paired"][stage][f"{new}_minus_{old}_{cm}"]
                    if new=="C" and cm=="10":
                        signs.append(regions["full"]["net"]>0)
                    for key,row in regions.items():
                        t = np.asarray(row["transitions"])
                        self.assertEqual(int(t.sum()),row["n"])
                        self.assertEqual(row["net"],row["gain"]-row["harm"])
                        self.assertEqual(row["net"],sum(row["per_view_net"]))
                        if key in ("full","edge","object"):
                            for arm,axis in ((left,1),(right,0)):
                                source = arm if key=="full" else arm["regions"][key]
                                table = source["counts"][cm] if key=="full" else source[cm]
                                np.testing.assert_array_equal(t.sum(axis),table)
        self.assertEqual(data["both_positive"],all(signs))

    def test_final_prefix_matches_last_view(self):
        for arm in self.result["arms"].values():
            a,b = (arm[k]["views"][-1] for k in ("prefix","final"))
            for key in ("counts","regions","points","sse","query_hash"):
                self.assertEqual(a[key],b[key])


if __name__=="__main__":
    unittest.main()
