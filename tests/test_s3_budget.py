from hashlib import sha256
import json
from pathlib import Path
import unittest
import numpy as np

from splatgain.footprint import budget,radius


class Footprint(unittest.TestCase):
    def test_tangent_only_and_excluded_ids(self):
        s = np.log(np.array([[.003,.004,.2],[.006,.001,.5],[.01,.01,.01],[.1,.2,.3]]))
        g = np.array([2,2,0,-1])
        r = radius(dict(log_scale=s),g)
        self.assertAlmostEqual(r[0],.05)
        self.assertAlmostEqual(r[2],.029)
        self.assertEqual(np.count_nonzero(r),2)

    def test_veto_only_changes_expansion(self):
        a = np.arange(48)%7
        mask = np.arange(48)<20
        b = budget(a,mask)
        changed = (a==6)&~mask
        np.testing.assert_array_equal(a!=b,changed)
        self.assertTrue((b[changed]==0).all())
        b = budget(a,mask,np.full(48,3))
        self.assertTrue((b[changed]==3).all())
        with self.assertRaises(ValueError):
            budget(a,mask,a)

    def test_recorded_policies_respect_scope(self):
        root = Path(__file__).resolve().parents[1]/"results/s3"
        src = (root/"fits.json").read_bytes()
        doc = json.loads((root/"budget.json").read_bytes())
        self.assertEqual(doc["source"],sha256(src).hexdigest())
        original = json.loads(src)["clips"]
        for n,c in doc["clips"].items():
            for e,b in zip(c["events"],original[n]["events"],strict=True):
                self.assertEqual(e["cohort_hash"],b["cohort_hash"])
                self.assertEqual(len(e["choices"]),63)
                active = e["report"]["active"]
                self.assertLessEqual(active["r25"],active["r50"])
                self.assertLessEqual(active["r50"],active["r75"])
                for k,text in e["choices"].items():
                    if k in b["choices"]:
                        self.assertEqual(text,b["choices"][k])
                        continue
                    option,base = k.split("_",1)
                    if option=="pre" and base.startswith("global_"):
                        base = base[7:]
                    before = b["choices"][base]
                    for u,v in zip(before,text,strict=True):
                        if u!=v:
                            self.assertEqual(u,"6")
                            self.assertIn(v,"012345" if option.endswith("geo") else "0")
