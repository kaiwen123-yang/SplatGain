import csv
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.s9_coverage import ROOT, choose, contacts, thin


class CoverageTests(unittest.TestCase):
    def test_unlabelled_regions(self):
        z = np.ones((120,160))
        z[:,59:61] = .5
        rgb = np.zeros((120,160,3))
        rgb[90:92] = 1
        scores = thin(rgb,z)
        self.assertGreater(scores[60,59],scores[60,80])
        self.assertGreater(scores[90,80],scores[60,80])
        v = SimpleNamespace(rgb=rgb,depth=z)
        plans = list(choose(v))
        self.assertEqual(len(plans),9)
        for kind,side,count,cells,mask in plans:
            self.assertEqual(mask.sum(),side*side*count)
            self.assertEqual(len(cells),count)
            if count == 4:
                self.assertEqual(len({(u//80,v//60) for u,v in cells}),4)
            if kind=="jump" and count==1:
                self.assertTrue(mask[0,59] or mask[0,60])

    def test_ellipse_cutoff_and_occlusion_free_overlap(self):
        screen = np.array([[x,2,1,1,0,1] for x in (0.,3.,8.,9.)])
        mask = np.zeros((3,10),bool)
        np.testing.assert_array_equal(contacts(screen,mask),np.zeros((4,3),bool))
        mask[2,0] = True
        np.testing.assert_array_equal(contacts(screen,mask),
            [[1,1,1],[0,1,1],[0,0,1],[0,0,0]])
        # Covariance with a positive off-diagonal is wider along the diagonal.
        ellipses = np.array([[3,5,1,1,b,1] for b in (.5,-.5)])
        self.assertEqual(contacts(ellipses,mask)[:,2].tolist(),[True,True])
        self.assertEqual(contacts(ellipses,mask)[:,1].tolist(),[False,False])
        ellipses[:,0] = 2
        ellipses[:,1] = 4
        self.assertEqual(contacts(ellipses,mask)[:,1].tolist(),[True,False])

    def test_paired_receipts(self):
        with (ROOT/"results/s9/coverage.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),270)
        ids = set()
        for r in rows:
            key = (r["room"],r["query"],r["method"],r["side"],r["count"])
            self.assertNotIn(key,ids)
            ids.add(key)
            for k in ("births","q_center","q_sigma3","q_sigma8","mask_samples","mask_births"):
                if not r["all_"+k]:
                    self.assertIn(r["room"],("vista","meeting"))
                    self.assertEqual((r["selected_"+k],r["expected_"+k]),("",""))
                    continue
                total = int(r["all_"+k])
                self.assertLessEqual(int(r["selected_"+k]),total)
                self.assertAlmostEqual(float(r["expected_"+k]),int(r["pixels"])*total/19200)
            for prefix in ("all_","selected_"):
                self.assertLessEqual(int(r[prefix+"q_sigma3"]),int(r[prefix+"q_sigma8"]))
            self.assertEqual(int(r["repair"])-int(r["harm"]),int(r["delta_all_ok10"]))
            self.assertEqual(int(r["obj_repair"])-int(r["obj_harm"]),int(r["delta_obj_ok10"]))
            if int(r["selected_q_sigma8"])==0:
                self.assertEqual(r["full_obj_sse"],r["muted_obj_sse"])
                self.assertEqual(int(r["obj_repair"])+int(r["obj_harm"]),0)

    def test_original_vs_s8_keep(self):
        with (ROOT/"results/s9/coverage.csv").open(encoding="utf8") as f:
            rows = [r for r in csv.DictReader(f) if r["method"]=="jump" and r["count"]=="1"]
        self.assertEqual(len(rows),30)
        for name in ("vista","vista_new","vista_b3","meeting"):
            with (ROOT/f"results/s8/joint_{name}.csv").open(encoding="utf8") as f:
                prior = {(r["query"],r["arm"]):r for r in csv.DictReader(f) if r["case"]=="0"}
            for r in rows:
                if r["room"] != name:
                    continue
                a,b = (prior[r["query"],arm] for arm in ("standard","keep"))
                self.assertEqual(r["state"],a["state"])
                self.assertEqual(int(r["selected_births"]),int(a["available0"])+int(a["available1"]))
                for key in ("obj_ok10","all_ok10","all_ok5","edge_ok10","obj_ok2"):
                    self.assertEqual(int(r["delta_"+key]),int(a[key])-int(b[key]))
