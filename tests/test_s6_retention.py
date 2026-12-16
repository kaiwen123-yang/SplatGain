import json
from pathlib import Path
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None

from splatgain.retention import evidence,roll
from splatgain.real.sequence import Frame

ROOT = Path(__file__).resolve().parents[1]/"results/s6"


class Lifetime(unittest.TestCase):
    def test_lookahead_and_censoring(self):
        x = np.array([[9.,-.5,2.,-3.],[9.,-1.,9.,3.]])
        valid = np.array([[0,1,1,1],[0,1,0,1]],bool)
        np.testing.assert_allclose(roll(x,valid,.5),[[0,.5,2,-3],[0,-1,0,3]])
        np.testing.assert_array_equal(roll(x,valid,0.),x*valid)
        with self.assertRaises(ValueError):
            roll(x,valid,2.)

    def test_visible_hidden_and_matches(self):
        v = Frame("frame",1.,np.eye(3),np.eye(4),np.ones((120,160,3)),np.ones((120,160)))
        f = dict(ids=np.arange(3),center=np.array([[0,0,1.],[0.,0.,.8],[0.,0.,2.]]))
        h = np.array([0,1])
        x = evidence(f,np.array([1,2]),h*0,np.zeros((2,3)),h,np.array([0,1,3]),v,1)
        np.testing.assert_allclose(x[0,[0,1,5,6,7,8,9,10,11]],[2,1,1.5,1,.5,1,1,.5,.5])
        with self.assertRaises(ValueError):
            evidence(f,h,h,np.zeros((2,3)),h,np.zeros(3),v,1)

    @unittest.skipUnless(torch is not None,"PyTorch required")
    def test_restore_is_exact_and_causal(self):
        from splatgain.duration import advance,remember
        f = dict(ids=np.arange(2),log_scale=np.array([[1.,2.,3.],[3.,4.,5.]]))
        idx = np.array([0,1])
        original = f["log_scale"].copy()
        old = remember(0,f,idx,np.ones(2),np.array([6,6]),np.array([.015,.030]))
        f["log_scale"] += .25
        out,alive,removed,total = advance([old],1,f,np.ones(2),None,"tier")
        self.assertEqual((removed,total),(1,2))
        np.testing.assert_array_equal(out["log_scale"][1],original[1])
        np.testing.assert_array_equal(f["log_scale"],original+.25)
        self.assertEqual(alive[0].ids.tolist(),[0])
        with self.assertRaises(ValueError):
            advance([old],0,f,np.ones(2),None,"tier")

    def test_splits_and_counts(self):
        d = json.loads((ROOT/"ages.json").read_bytes())["clips"]
        self.assertEqual(sum(v["trials"] for v in d.values()),20946)
        for v in d.values():
            self.assertEqual(2*(v["positions"]+v["both"]),v["trials"])
            self.assertEqual(v["future_only"],0)
        fits = json.loads((ROOT/"value.json").read_bytes())["fits"]
        self.assertEqual(len(fits),45)
        for v in fits:
            self.assertEqual(set(v["train"]),set(d)-{v["held"]})
