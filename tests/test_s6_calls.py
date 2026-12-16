from hashlib import sha256
from pathlib import Path
import json
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]/"results/s6"


@unittest.skipUnless(torch is not None,"requires PyTorch")
class Models(unittest.TestCase):
    def test_admission_includes_no_call_and_fixed_cost(self):
        from splatgain.callvalue import schedule
        active = np.array([True,True,False,True])
        gain = np.array([.1,.2,5.,-.5])
        kw = dict(active=active,n=10000,cost=[1.,.5],fraction=1.)
        self.assertEqual(schedule(gain,**kw,price=1.).tolist(),[])
        self.assertEqual(schedule(gain,**kw,price=.01,limit=1.6).tolist(),[1])
        self.assertEqual(schedule(gain,**kw,price=0.).tolist(),[0,1])
        self.assertEqual(schedule(-abs(gain),**kw,price=0.).tolist(),[])

    def test_history_only_permutation_and_empty_rows(self):
        from splatgain.point_expert import PointExpert,misalign
        torch.set_num_threads(1)
        torch.manual_seed(111)
        x,t = torch.rand(6,3,15),torch.rand(6,8,3,22)
        t[0] = 0.
        t[1,1:,:2] = 0.
        p = misalign(t)
        self.assertTrue(torch.equal(p[:,:,2],t[:,:,2]))
        self.assertTrue(torch.equal(p[1],t[1]))
        self.assertTrue(torch.equal(p.sort(1).values,t.sort(1).values))
        for mode in ("attention","mlp"):
            m = PointExpert(mode)
            y = m(x,t)
            self.assertTrue(torch.isfinite(y).all())
            self.assertEqual(y.shape,(6,6,2,2))
            torch.testing.assert_close(y[2:4],m(x[2:4],t[2:4]))
            y.sum().backward()
            self.assertGreater(m.frame[0].weight.grad.abs().sum(),0.)


class Outcomes(unittest.TestCase):
    def test_nested_training_and_locks(self):
        fits = json.loads((ROOT/"gate.json").read_bytes())["fits"]
        self.assertEqual(len(fits),60)
        self.assertTrue(all(r["held"] not in r["train"] for r in fits))
        d = json.loads((ROOT/"calls.json").read_bytes())["episodes"]
        self.assertEqual(len(d),48)
        self.assertEqual(sum(v["checks"] for v in d.values()),11646)
        for key in ("decisions","extra"):
            doc = json.loads((ROOT/(key+".json")).read_bytes())
            for k,h in doc["source"].items():
                self.assertEqual(h,sha256((ROOT/(k+".json")).read_bytes()).hexdigest())
            for n,entries in doc["clips"].items():
                for row in entries.values():
                    for event in row["events"]:
                        sites = event["sites"]
                        for t in ("random","gap","conflict","regret"):
                            self.assertEqual(len(sites[t]),len(sites["joint"]))
                        self.assertTrue(set(sites["joint"])<=set(sites["full"]))
                        self.assertLessEqual(len(sites["joint"]),np.ceil(.25*len(sites["full"])))
                        if key=="extra":
                            for t in ("fixed_regret","fixed_random","fixed_conflict"):
                                self.assertEqual(len(sites[t]),len(sites["fixed"]))

    def test_paired_query_evidence(self):
        d = json.loads((ROOT/"audit.json").read_bytes())
        for k,h in d["source"].items():
            self.assertEqual(sha256((ROOT/(k+".json")).read_bytes()).hexdigest(),h)
        trials = [r for c in d["clips"].values() for r in c.values()]
        self.assertEqual(sum(v["positions"]["fixed"]["selected"] for v in trials),1152)
        self.assertEqual(sum(v["positions"]["joint"]["selected"] for v in trials),0)
        for v in trials:
            for d in v["sign"].values():
                self.assertEqual(np.sum(d["sensor"]),np.sum(d["consensus"]))
            for z in v["positions"].values():
                self.assertTrue(np.all(np.add(z["loss"],z["benefit"])<=z["changed"]))

    def test_static_scores(self):
        doc = json.loads((ROOT/"scores.json").read_bytes())
        for k,h in doc["source"].items():
            self.assertEqual(h,sha256((ROOT/(k+".json")).read_bytes()).hexdigest())
        for clip in doc["clips"].values():
            self.assertEqual(len(clip["arrival"]),175)
            for t in ("arrival","final"):
                for k,v in clip[t].items():
                    self.assertEqual(sum(v["total"][:4]),sum(clip[t]["keep"]["total"][:4]))
                    self.assertEqual(v["total"][1],sum(v["correct10"]))
                    self.assertEqual(v["correct10"][-1],clip["final"][k]["correct10"][-1])
                    if k.startswith("call_") and k.count("_")==1:
                        self.assertEqual(v["total"],clip[t][k.replace("call","local")]["total"])
