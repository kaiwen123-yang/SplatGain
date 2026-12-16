import csv
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.s8_handoff import check, project
from experiments.s8_stress import delta
from splatgain.window import UNITS

ROOT = Path(__file__).resolve().parents[1]/"results/s8"


def rows(name):
    result = []
    for f in sorted(ROOT.glob(name+"_*.csv")):
        with f.open(encoding="utf8") as stream:
            result.extend(csv.DictReader(stream))
    return result


class Handoff(unittest.TestCase):
    def test_bilinear_scalar_and_channels(self):
        a = np.arange(12.).reshape(3,4)
        xy = np.array([[.5,.5],[2.,1.]])
        np.testing.assert_allclose(project(a,xy),[2.5,6])
        np.testing.assert_allclose(project(a[...,None],xy),[[2.5],[6.]])

    def test_check_requires_both_and_shared_support(self):
        y,x = np.indices((128,160))
        view = SimpleNamespace(depth=1.+x*.001,rgb=np.repeat(x[...,None]/160.,3,axis=-1),
                               K=np.array([[120.,0.,80.],[0.,120.,64.],[0.,0.,1.]]))
        t = np.eye(4)
        shifted = t.copy()
        shifted[0,3] = .015
        d = check(view,t,view,shifted,t)
        inv = check(view,t,view,t,shifted)
        self.assertEqual(d["pairs"],inv["pairs"])
        self.assertEqual((d["accept"],inv["accept"]),(1,0))
        self.assertAlmostEqual(d["depth_gain"],-inv["depth_gain"])
        view.rgb.fill(0)
        self.assertEqual(check(view,t,view,shifted,t)["accept"],0)
        view.depth.fill(0)
        self.assertEqual(check(view,t,view,shifted,t)["pairs"],0)

    def test_dose_scales_same_direction(self):
        first = delta("bonn",2,1)*UNITS
        self.assertAlmostEqual(np.linalg.norm(first[:3]),.001)
        self.assertAlmostEqual(np.linalg.norm(first[3:6]),.0006)
        np.testing.assert_allclose(20*first,delta("bonn",2,20)*UNITS)

    def test_same_anchors_and_held_denominators(self):
        single,repeated,transfer = [rows(k) for k in ("single","repeated","transfer")]
        self.assertEqual((len(single),len(repeated),len(transfer)),(228,456,152))
        base = {(r["room"],r["query"],r["clock"]):r for r in repeated if r["arm"]=="standard"}
        self.assertEqual(len(base),76)
        for d in single+repeated+transfer:
            old = base[d["room"],d["query"],d["clock"]]
            for k in ("all_rays","obj_rays","edge_rays","channels"):
                self.assertEqual(old[k],d[k])
            if d["arm"]=="standard":
                self.assertEqual(d["state"],old["state"])
            if "repair" in d:
                self.assertEqual(int(d["repair"])-int(d["harm"]),int(d["all_ok10"])-int(old["all_ok10"]))
        # No complete veto gate accepted in the no-injection runs.
        for d in transfer:
            if d["arm"]=="veto":
                self.assertEqual(d["accept"],"0")
                self.assertEqual(d["state"],base[d["room"],d["query"],d["clock"]]["state"])

    def test_stress_control(self):
        stress, frozen = rows("stress"),rows("handoff")
        self.assertEqual((len(stress),len(frozen)),(570,1216))
        cases = {}
        for d in stress:
            key = (d["room"],d["step"],d["mm"])
            cases.setdefault(key,[]).append(d)
        self.assertEqual(len(cases),190)
        for group in cases.values():
            self.assertEqual({d["arm"] for d in group},{"base","fixed","refresh"})
            for key in ("accept","fit_mm","pairs","frozen"):
                self.assertEqual(len({d[key] for d in group}),1)
            for d in group:
                expected = int(d["pairs"])>=100 and float(d["depth_gain"])>0 and float(d["color_gain"])>0
                self.assertEqual(bool(int(d["accept"])),expected)
