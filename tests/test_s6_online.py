from pathlib import Path
from hashlib import sha256
import json
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None

from experiments.s6_table import QUALITY,ROOMS,S6,read


class Online(unittest.TestCase):
    @unittest.skipUnless(torch is not None,"PyTorch")
    def test_bounded_second_batch(self):
        from splatgain.duration import remember,advance
        from splatgain.real.sequence import Frame
        class WillContinue:
            def __call__(self,x):
                return torch.ones(x.shape[:2]),None
        hits = np.ones(2,int)
        f = dict(ids=np.arange(2),center=np.array([[0.,0.,1.],[1.,1.,1.]]),log_scale=np.ones((2,3)))
        v = Frame("v",0,np.eye(3),np.eye(4),np.zeros((120,160,3)),np.ones((120,160)))
        old = remember(0,f,np.arange(2),hits,np.array([6,6]),np.array([.020,.045]))
        f["log_scale"] *= 2
        branch,active,n,_ = advance([old],1,f,hits,v,"cap2",WillContinue())
        self.assertEqual(n,0)
        branch,active,n,_ = advance(active,2,branch,hits,v,"cap2",WillContinue())
        self.assertEqual(n,1)
        np.testing.assert_array_equal(branch["log_scale"],[[2,2,2],[1,1,1]])
        self.assertEqual(active[0].ids.tolist(),[0])

    @unittest.skipUnless(torch is not None,"PyTorch")
    def test_ineligible_prices_and_changes(self):
        from splatgain.hurdle import Hurdle,loss
        model = Hurdle()
        x = torch.rand(4,3,15)
        rates = torch.rand(4,6,2)
        p = model(x,rates,torch.tensor([.02,.03,.06,.06]))
        self.assertEqual(p[0][2:].sum(),0.)
        self.assertEqual(p[0][1,:,1].sum(),0.)
        v = torch.zeros(4,2,2)
        loss(p,v,v.bool()).backward()
        self.assertTrue(torch.isfinite(model.net[0].weight.grad).all())

    def test_all_maps_and_matching_sites(self):
        for n in ROOMS:
            original = read(S6,"primary",n)["arms"]["keep"]
            for suite in QUALITY:
                doc = read(S6,suite,n)
                self.assertEqual(doc["seeds"],[11,29,47])
                self.assertEqual(doc["arms"]["keep"]["events"],original["events"])
                for k,r in doc["arms"].items():
                    self.assertEqual(r["centres"],original["centres"])
                    self.assertEqual(r["arrival"]["per_view"][-1],r["final"]["per_view"][-1])
                    for clock in ("arrival","final"):
                        for t in ("10","5"):
                            c = np.asarray(r[clock]["paired"][t])
                            np.testing.assert_array_equal(c.sum(0),r[clock]["counts"][t])
                            np.testing.assert_array_equal(c.sum(1),original[clock]["counts"][t])
                    if k=="keep":
                        continue
                    self.assertEqual(r["events"][0]["retired"],0)
                    for e in r["events"]:
                        self.assertEqual(len(e["groups"]),len(set(e["groups"])))
                        self.assertLessEqual(e["changed"],len(e["groups"]))
                for s in ("11","29","47"):
                    if suite in ("equal","conditional","primary"):
                        keys = {"equal":("fixed","fixed_mlp","fixed_wrong","fixed_current"),
                                "conditional":("hurdle","hurdle_mlp","hurdle_wrong","hurdle_current"),
                                "primary":("call","matched")}[suite]
                        shape = [[r["groups"] for r in doc["arms"][k+"_"+s]["events"]] for k in keys]
                        for v in shape[1:]:
                            self.assertEqual(v,shape[0])
                    if suite=="primary":
                        self.assertEqual(doc["arms"]["call_"+s]["events"],doc["arms"]["local_"+s]["events"])

    def test_sensor_scan_accounting(self):
        for n in ROOMS[:4]:
            doc = read(S6,"paired",n)
            self.assertEqual(len(doc["arms"]),12)
            for suite,h in doc["source"].items():
                self.assertEqual(h,sha256((S6/suite/(n+".json")).read_bytes()).hexdigest())
            for r in doc["arms"].values():
                for t in ("arrival","final"):
                    c,d,e = r[t]
                    self.assertEqual(c[1]+c[7],c[8])
                    self.assertGreaterEqual(c[0],d[0])
                    self.assertGreaterEqual(d[0],e[0])
                    self.assertGreaterEqual(d[4],e[4])
