from hashlib import sha256
import json
from pathlib import Path
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parents[1]/"results/s5"


@unittest.skipUnless(torch is not None,"needs torch")
class ExpertTest(unittest.TestCase):
    def test_equal_parameters_and_selective_prediction(self):
        from splatgain.hard import Expert,decide
        torch.set_num_threads(1)
        torch.manual_seed(4)
        x,t = torch.rand(9,3,15),torch.rand(9,16,16)
        t[0] = 0
        for k in ("attention","mlp","uniform"):
            m = Expert(k)
            v = m(x,t)
            self.assertEqual(v.shape,(9,6,2,2))
            self.assertTrue(torch.isfinite(v).all())
            self.assertEqual(sum(p.numel() for p in m.parameters()),17572)
            torch.testing.assert_close(v[[7,1]],m(x[[7,1]],t[[7,1]]))
            self.assertEqual(decide(v).shape,(9,))
            v.sum().backward()
            self.assertTrue(torch.isfinite(m.readout[-1].weight.grad).all())

    def test_values_only_and_terminal_veto(self):
        from splatgain.hard import shuffle_visible,decide
        v = torch.arange(8.).reshape(2,4,1)
        mask = torch.tensor([[True,False,True,False],[False]*4])
        self.assertEqual(shuffle_visible(v,mask).flatten().tolist(),[2,1,0,3,4,5,6,7])
        x = torch.zeros(1,6,2,2)
        x[0,3,0,0],x[0,3,1,1] = 4,1
        self.assertEqual(decide(x).item(),4)
        self.assertEqual(decide(x,"guard").item(),0)

    def test_ranking_loss(self):
        from experiments.s5_retry import relative
        y = torch.zeros(1,6,2,2)
        y[:,2,:,0] = 2.
        self.assertLess(relative(y,y),relative(y.flip(-1),y))
        self.assertEqual(relative(y,torch.zeros_like(y)),0.)


class Frozen(unittest.TestCase):
    def test_decisions_and_nonselected_positions(self):
        raw = (ROOT/"fits.json").read_bytes()
        d = json.loads(raw)
        lock = (ROOT/"select.json").read_bytes()
        first = json.loads(lock)["clips"]
        self.assertEqual(d["selection"],sha256(lock).hexdigest())
        self.assertEqual(len(d["fits"]),165)
        for v in d["fits"]:
            self.assertNotIn(v["held"],v["train"])
        scores = json.loads((ROOT/"scores.json").read_bytes())
        self.assertEqual(scores["source"],sha256(raw).hexdigest())
        for n,record in d["clips"].items():
            self.assertEqual(len(scores["clips"][n]["arrival"]),120)
            for i,r in enumerate(record["events"]):
                for s in ("11","29","47"):
                    b = first[n][s]["events"][i]
                    for k,route in (("attention","mixed"),("mlp","mixed"),("attention_random","random")):
                        new = r["choices"][k+"_"+s]
                        self.assertTrue(all(j in b["groups"][route] or a==c
                            for j,(a,c) in enumerate(zip(b["actions"],new,strict=True))))

    def test_oracle_and_common_denominator(self):
        d = json.loads((ROOT/"opportunity.json").read_bytes())
        self.assertEqual(d["fits"],sha256((ROOT/"fits.json").read_bytes()).hexdigest())
        for v in d["clips"].values():
            for c in ("arrival","final"):
                r = v[c]
                self.assertEqual(r["mixed"][0],r["random"][0])
                self.assertGreaterEqual(r["oracle"][2],max(y[2] for k,y in r.items() if k not in ("full","half")))
                for row in r.values():
                    self.assertLessEqual(row[5],row[2])
                    self.assertLessEqual(row[6],row[2])
                for key in ("sensor","consensus"):
                    self.assertEqual(np.sum(v[c+"_common_sign"][key]),v["interventions"]*3)
