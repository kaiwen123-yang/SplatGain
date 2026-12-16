import csv
from pathlib import Path
import unittest

import numpy as np

from experiments.s8_joint import stress
from experiments.s8_reassociate import labels
from experiments.s8_window import center, crop, observations
from splatgain.real.sequence import Frame
from splatgain.window import camera, optimize, linearize, ACTIONS, UNITS

ROOT = Path(__file__).resolve().parents[1]
try:
    import torch
except ImportError:
    torch = None


class JointTests(unittest.TestCase):
    def test_shared_pose_and_derivative(self):
        rng = np.random.default_rng(15)
        A = rng.normal(size=(24,8))
        B = rng.normal(size=(24,2))
        r = rng.normal(size=24)
        x = rng.normal(size=8)
        obs = lambda v,a:r-A@v-B@a
        val,J = linearize(obs,x,ACTIONS[1])
        np.testing.assert_allclose(J,A,atol=1e-12)
        np.testing.assert_allclose(val,r-A@x-B[:,0])
        T = camera(np.eye(4),x)
        np.testing.assert_allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-12)

    def test_active_menu_and_crossed_moves(self):
        for flags in ((False,False),(True,False),(False,True),(True,True)):
            def residual(x,a):
                return np.r_[(2-a[0]-x[0]), 4.-3*a[1]-x[6], x[1:4]]
            choices,info = optimize(residual,flags)
            self.assertEqual(info["choices"],2**sum(flags))
            for q in choices.values():
                self.assertTrue(np.all(ACTIONS[q.action]<=flags))
            self.assertLessEqual(choices["branch"].loss,choices["standard"].loss)
            np.testing.assert_array_equal(choices["swap"].x,choices["sequential"].x)
            self.assertEqual(choices["swap"].action,choices["branch"].action)
            self.assertEqual(choices["locked"].action,choices["sequential"].action)

    def test_no_unobserved_truth(self):
        v = Frame("v",0.,np.eye(3),np.eye(4),np.zeros((120,160,3)),np.zeros((120,160)))
        v.depth[65:85,50:65] = 1.
        mid = center(v)
        sub = crop(v,mid)
        self.assertEqual(sub.size,(20,20))
        vec = observations(sub,np.zeros((20,20,6)))
        self.assertEqual(len(vec),1200+2*np.count_nonzero(sub.depth))
        ids = np.array([0,80*160+60])
        group,_ = labels(v,ids,np.array([60,80]))
        np.testing.assert_array_equal(group,[-1,0])

    def test_matched_interventions(self):
        for code in range(8):
            d,s,h = stress(code,9)
            np.testing.assert_allclose(d,stress(code&1,9)[0])
            self.assertAlmostEqual(np.linalg.norm((d*UNITS)[:3]),.020*(code&1))
            self.assertAlmostEqual(np.linalg.norm((d*UNITS)[3:6]),.012*(code&1))
            self.assertAlmostEqual(abs(s),.035 if code&2 else 0)
            self.assertEqual(h,bool(code&4))

    @unittest.skipIf(torch is None,"needs seed map")
    def test_local_model_matches_actual_commit(self):
        from splatgain.seedmap import SeedMap
        from experiments.s8_window import Window
        from splatgain.window import Choice
        k = np.array([[96.,0.,79.5],[0.,96.,59.5],[0.,0.,1.]])
        depth = np.full((120,160),1.,np.float32)
        depth[:,78:82] = 0.
        old = Frame("old",0.,k,np.eye(4),np.zeros((120,160,3),np.float32),depth)
        now = Frame("now",1.,k,np.eye(4),old.rgb.copy(),np.ones_like(depth))
        model = SeedMap(max_additions=3072)
        model.update(old)
        w = Window(model,now,old,np.array([80,60]),None,None)
        x = np.array([.1,-.35,.35,-.12,.48,.1,.6,.75])
        fit,T = w.field(x,ACTIONS[3])
        actual,pose = w.write(Choice(x,3,0.))
        np.testing.assert_array_equal(T,pose)
        for key in ("center","orientation","log_scale","opacity_logit","rgb"):
            np.testing.assert_allclose(fit[key],getattr(actual.field,key).numpy()[fit["ids"]],atol=2.e-6)

    def test_sealed_results(self):
        root = ROOT/"results/s8"
        total = count = 0
        for path in sorted(root.glob("joint_*.csv")):
            with path.open(encoding="utf8") as f:
                lines = list(csv.DictReader(f))
            total += len(lines)
            grouped = {}
            for r in lines:
                grouped.setdefault((r["case"],r["step"]),{})[r["arm"]]=r
            for v in grouped.values():
                self.assertEqual(len(v),12)
                self.assertEqual(len({r["frozen"] for r in v.values()}),1)
                for r in v.values():
                    self.assertEqual(int(r["all_ok10"])-int(v["keep"]["all_ok10"]),
                                     int(r["repair"])-int(r["harm"]))
                self.assertLessEqual(float(v["branch"]["cost"]),float(v["standard"]["cost"])+1.e-9)
            with path.with_name(path.name.replace("joint_","reassociate_")).open(encoding="utf8") as f:
                for r in csv.DictReader(f):
                    count+=1
                    expected = grouped[r["case"],r["step"]][r["arm"]]
                    self.assertEqual(r["original"],expected["state"])
                    self.assertEqual(r["frozen"],expected["frozen"])
                    self.assertLessEqual(int(r["common"]),min(int(r["actual"]),int(r["initial"])))
        self.assertEqual((total,count),(3648,1520))
