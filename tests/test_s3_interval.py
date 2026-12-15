import json
from pathlib import Path
import unittest
import numpy as np

from splatgain.interval import effects,axial


class Intervals(unittest.TestCase):
    def test_no_effect_and_missing(self):
        a = np.array([1.,np.inf,1.,0.,1.])
        b = np.array([1.,1.,np.inf,0.,1.1])
        plus,minus = effects(a,b,1.,.05)
        np.testing.assert_allclose(plus,[0,1,0,0,0],atol=1.e-12)
        np.testing.assert_allclose(minus,[0,0,1,0,.5],atol=1.e-12)
        self.assertAlmostEqual(axial(20),.1)
        with self.assertRaises(ValueError):
            effects(1,2,1,0)

    def test_same_truth_draw_against_quadrature(self):
        rng = np.random.default_rng(2026)
        z = rng.uniform(.15,8.,(90,1))
        u = axial(z)
        a,b = z+rng.uniform(-.21,.21,(2,90,1))
        a = np.maximum(.001,a)
        b = np.maximum(.001,b)
        win,harm = effects(a,b,z,u)
        samples = z+u*np.linspace(-.99995,.99995,20000)
        old,new = abs(a-samples)<=.1,abs(b-samples)<=.1
        np.testing.assert_allclose(win[:,0],(new&~old).mean(1),atol=.0001)
        np.testing.assert_allclose(harm[:,0],(old&~new).mean(1),atol=.0001)
        self.assertTrue((win+harm<=1.0000001).all())

    def test_measured_residual_partition(self):
        root = Path(__file__).resolve().parents[1]/"results/s3"
        audit = json.loads((root/"interval_audit.json").read_bytes())
        for rows in audit["clips"].values():
            for v in rows.values():
                self.assertEqual(v[4]-v[2],v[7]+v[8])
                self.assertEqual(v[5],v[9]+v[10])
                self.assertLessEqual(v[1],v[0])
        fits = json.loads((root/"soft.json").read_bytes())
        self.assertEqual(len(fits["fits"]),72)
        self.assertEqual({k for k in fits["clips"]},set(audit["clips"]))
        for v in fits["fits"]:
            self.assertNotIn(v["held"],v["train"])
