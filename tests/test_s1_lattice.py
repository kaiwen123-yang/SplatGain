import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"experiments")]
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from s1_lattice import sample
    from splatgain.real.sequence import Frame


class LatticeTests(unittest.TestCase):
    def test_width_preserves_unedited_baselines(self):
        from s1_width import width_only
        original = dict(log_scale=np.zeros((5,3)),center=np.ones((5,3)))
        changed = width_only(original,4.)
        self.assertIs(changed["center"],original["center"])
        np.testing.assert_array_equal(original["log_scale"],0)
        np.testing.assert_allclose(np.exp(changed["log_scale"]),4.)
        def scenes(name):
            return json.loads((ROOT/"results/s1"/name).read_text())["clips"]
        dense,coarse = scenes("density.json"),scenes("lattice/fixed3072.json")
        for name,rows in scenes("width.json").items():
            self.assertEqual(rows["dense"]["counts"],dense[name]["budgets"]["3072"]["final"]["counts"])
            self.assertEqual(rows["coarse"]["counts"],coarse[name]["final"]["counts"])
            for key,alt in (("dense","dense_wide"),("coarse_narrow","coarse")):
                self.assertEqual(rows[key]["points"],rows[alt]["points"])
                self.assertEqual(rows[key]["valid"],rows[alt]["valid"])
                self.assertLessEqual(rows[alt]["counts"]["10"][3],rows[key]["counts"]["10"][3])

    @unittest.skipUnless(torch is not None,"requires mapper")
    def test_ray_equivalence(self):
        frame = Frame("a",1.,np.array([[390.,0,320],[0,391.,241],[0,0,1]]),np.eye(4),
                      np.zeros((480,640,3)),np.arange(480*640).reshape(480,640))
        for x,y in ((1,1),(3,3),(1,3),(3,1)):
            reduced = sample(frame,4,(x,y))
            self.assertEqual(reduced.size,(120,160))
            np.testing.assert_array_equal(reduced.depth,frame.depth[y::4,x::4])
            np.testing.assert_allclose(np.linalg.solve(frame.K,[4*32+x,4*55+y,1]),
                                       np.linalg.solve(reduced.K,[32,55,1]))

    def test_same_native_pixels_all_configurations(self):
        def load(k):
            return json.loads((ROOT/"results"/k).read_text())["clips"]
        old = load("s1/hires.json")
        ext = load("s0/geometry.json")
        rgb = load("s0/rgb.json")
        for name in ("fixed48","fixed768","cycle768","fixed3072"):
            new = load(f"s1/lattice/{name}.json")
            self.assertEqual(set(old), set(new))
            for k,v in new.items():
                self.assertEqual(v["inputs"],ext[k]["receipt"]["inputs"])
                self.assertEqual(v["inputs"],old[k]["inputs"])
                for when in ("prefix","final"):
                    for a,b in zip(v[when]["views"],old[k][when]["views"],strict=True):
                        self.assertEqual(a["query_hash"],b["query_hash"])
                        self.assertEqual(sum(a["counts"]["10"]),sum(b["counts"]["10"]))
                for mode in ("rgb","dn"):
                    for a,b,c in zip(v["final"]["views"],ext[k]["methods"][mode]["views"],
                                     rgb[k]["methods"][mode]["views"],strict=True):
                        self.assertEqual(a["query"],b["uid"])
                        self.assertEqual(a["query"],c["uid"])
                        self.assertEqual(sum(a["counts"]["10"]),sum(b["counts"]["10"]))
                self.assertEqual(v["points"],sum(e["added"] for e in v["events"]))
                self.assertTrue(all(e["stride"]==4 for e in v["events"]))
