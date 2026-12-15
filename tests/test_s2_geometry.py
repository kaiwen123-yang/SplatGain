import json
from pathlib import Path
import unittest
import numpy as np

from splatgain.birth import apply, assignment, controls, regions, COUNT, MENU
from splatgain.real.sequence import Frame


class BirthEditTests(unittest.TestCase):
    def test_isolated_cohorts(self):
        f = Frame("a",0.,np.array([[120.,0.,80.],[0.,120.,60.],[0.,0.,1.]]),
                  np.eye(4),np.ones((120,160,3)),np.ones((120,160)))
        field = dict(ids=np.arange(4),center=np.array([[0,0,1],[.2,0,1.04],[0,.2,1],[2,0,1.]]),
                     orientation=np.repeat(np.eye(3)[None],4,0),log_scale=np.zeros((4,3)),
                     opacity_logit=np.full(4,np.log(4.)),rgb=np.ones((4,3)))
        r = regions(field,1,f)
        # (x,y)=(103,60) belongs to column 5, row 3.
        np.testing.assert_array_equal(r,[-1,29,36,-1])
        trial = controls(field,r,f,np.zeros(f.size))
        for name in MENU:
            for key in field:
                np.testing.assert_array_equal(trial[name][key][[0,3]],field[key][[0,3]])
        self.assertEqual(len(trial["add"]["ids"]),772)
        self.assertAlmostEqual(trial["center"]["center"][1,2],1.02)
        np.testing.assert_array_equal(field["log_scale"],0.)
        np.testing.assert_allclose(np.exp(trial["wide"]["log_scale"][1]),[1.25,1.25,1.])
        codes = assignment(r,np.full(COUNT,5))
        x = apply(field,codes,np.eye(3))
        self.assertAlmostEqual(1/(1+np.exp(-x["opacity_logit"][1])),.64)
        with self.assertRaises(ValueError):
            assignment(r,np.full(COUNT,len(MENU)))

    def test_frames_and_denominators(self):
        root = Path(__file__).resolve().parents[1]/"results"
        clips = json.loads((root/"s2/geometry.json").read_bytes())["clips"]
        baseline = json.loads((root/"s1/lattice/fixed3072.json").read_bytes())["clips"]
        self.assertNotIn("office",clips)
        self.assertEqual(sum(len(d["exposed"]) for d in clips.values()),38)
        for name,d in clips.items():
            base = d["arms"]["keep"]
            if name in baseline:
                self.assertEqual(base["counts"],baseline[name]["prefix"]["counts"])
            self.assertEqual(len(d["arms"]),10)
            for key,r in d["arms"].items():
                for cm,t in r["paired"].items():
                    np.testing.assert_array_equal(np.sum(t,1),base["counts"][cm])
                    np.testing.assert_array_equal(np.sum(t,0),r["counts"][cm])
                for i,row in enumerate(r["per_view"]):
                    self.assertEqual(row[3]-base["per_view"][i][3],d["additional"][i] if key=="add" else 0)
