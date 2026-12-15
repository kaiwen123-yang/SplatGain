from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from splatgain.b3.contribution import SCALE, targets, MODES, groups


def fixture():
    # View 1 repairs one of ten. View 2 makes two of twenty too near.
    c = np.zeros((2,2,4,4),dtype=int)
    c[:,0,1,1], c[:,1,1,1] = 9,18
    c[0,0,2,1], c[0,1,1,0] = 1,2
    c[1,0,1,1], c[1,1,0,0] = 10,2
    p = np.repeat(np.eye(4)[None],2,0)
    p[1,0,3] = .25
    return dict(single=c, double=c[0:1].copy(), full_counts=c[0].sum(1), nref=np.array([10,20]),
                query_ids=np.array(["a","b"]), poses=p, edges=np.array([[0,1]]))


def replicate(d, ids):
    return {k: (a if k=="edges" else a[:,ids] if k in ("single","double") else a[ids])
            for k,a in d.items()}


class ContributionTest(unittest.TestCase):
    def test_cost_and_support(self):
        d = fixture()
        self.assertAlmostEqual(targets(d,"pooled")["m"][0]/SCALE, -1/30)
        self.assertAlmostEqual(targets(d,"views")["m"][0]/SCALE, 0.)
        r = targets(d,"risk")
        self.assertAlmostEqual(r["m"][0]/SCALE, -.025)
        self.assertAlmostEqual(r["pos"][0], .05/1.5)
        self.assertAlmostEqual(r["neg"][0], .05)
        self.assertEqual(r["m"][1],0.)
        self.assertAlmostEqual(r["interaction"][0],0.)
        d["single"][0,0,1,1] += 1
        with self.assertRaises(ValueError):
            targets(d,"risk")

    def test_missing_reference(self):
        d=fixture()
        for k in ("single","double","full_counts","nref"):
            d[k].fill(0)
        with self.assertRaisesRegex(ValueError,"No valid"):
            targets(d,"risk")

    def test_source_duplication(self):
        d=fixture()
        r=replicate(d,[0,0,1])
        for mode in MODES:
            np.testing.assert_allclose(targets(d,mode)["m"],targets(r,mode)["m"])
        r["poses"][1,1,3] += .01
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            targets(r,"grouped")

    def test_camera_density(self):
        d=fixture()
        r=replicate(d,[0,0,1])
        r["query_ids"][1]="c"
        np.testing.assert_allclose(targets(d,"grouped")["m"],targets(r,"grouped")["m"])
        self.assertNotAlmostEqual(targets(d,"views")["m"][0],targets(r,"views")["m"][0])
        r["poses"][1,0,3] = .13
        self.assertEqual(groups(r["poses"],[0,1,2]),[[0],[1],[2]])

    def test_uniform_pixel_density(self):
        d=fixture()
        r=replicate(d,[0,1])
        for key in ("single","double","nref","full_counts"):
            r[key] *= 3
        for mode in ("pooled","views","grouped","risk"):
            np.testing.assert_allclose(targets(d,mode)["m"],targets(r,mode)["m"],atol=1e-10)
        np.testing.assert_allclose(3*targets(d,"raw")["m"],targets(r,"raw")["m"])

    def test_same_accuracy_different_proximity(self):
        d=fixture()
        d["single"][1,1,0,0]=0
        d["single"][1,1,3,0]=2
        self.assertAlmostEqual(targets(d,"grouped")["m"][1],0.)
        self.assertAlmostEqual(targets(d,"risk")["m"][1]/SCALE,-.025)
