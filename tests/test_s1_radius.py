import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s1_radius import edge_mask, edit


class RadiusTests(unittest.TestCase):
    def test_one_sided(self):
        depth = np.array([[1.,1.,2.,2.],[1.,0.,2.,2.]])
        np.testing.assert_array_equal(edge_mask(depth),[[0,1,0,0],[0,0,0,0]])
        self.assertFalse(edge_mask(np.array([[1.,0.,3.]])).any())

    def test_action_identity(self):
        z = np.array([[1.,1.,2.],[1.,1.,2.]])
        for m in ("edge","random_11"):
            a = dict(base=np.ones((3,8)),extra=np.ones((3,8)),
                     base_pixels=np.array([0,1,2]),peak_pixels=np.array([5,4,3,2]))
            self.assertEqual(edit(a,m,z,np.random.default_rng(11)),2)
            for k in ("base","extra"):
                self.assertTrue((np.delete(a[k],3,axis=1)==1).all())
                np.testing.assert_allclose(sorted(a[k][:,3]),[.8,1.,1.])

    def test_science_readback(self):
        results = json.loads((ROOT/"results/s1/radius.json").read_text())
        for spec in results["clips"].values():
            methods = spec["modes"]
            self.assertEqual(len(methods),6)
            for method,r in methods.items():
                self.assertEqual(sum(a+b for a,b,_ in r["events"]),r["points"])
                for clock in ("prefix","final"):
                    rows = r[clock]["views"]
                    self.assertEqual(len(rows)*3,len(r["events"]))
                    for key in set(rows[0])-{"uid","mse"}:
                        total = np.sum([row[key] for row in rows],axis=0)
                        stored = r[clock][key]
                        np.testing.assert_array_equal(total.sum(1),methods["base"][clock][key]["states"])
                        np.testing.assert_array_equal(total.sum(0)-total.sum(1),stored["delta"])
                        self.assertEqual(stored["gain"]-stored["harm"],stored["delta"][1])
