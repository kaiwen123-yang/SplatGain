import json
from hashlib import sha256
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]/"results/s5"


@unittest.skipUnless(torch is not None,"needs PyTorch")
class Adjustment(unittest.TestCase):
    def test_identity_and_gradients(self):
        from splatgain.correction import Correction,correction_loss,local_scores
        torch.set_num_threads(1)
        torch.manual_seed(77)
        x,t,p,y = torch.rand(4,3,15),torch.rand(4,16,16),torch.rand(4,6,2),torch.rand(4,6,2,2)
        for k in ("attention","mlp"):
            net = Correction(k)
            outputs = net(x,t,p)
            self.assertEqual(sum(v.numel() for v in net.parameters()),18146)
            torch.testing.assert_close(outputs.mean(-1),local_scores(p))
            torch.testing.assert_close(net.adjust(x,t,p),local_scores(p).argmax(1))
            loss = correction_loss(outputs,p,y)
            loss.backward()
            self.assertGreater(net.readout[-1].weight.grad.abs().sum(),0)
            self.assertTrue(torch.isfinite(loss))

    def test_separate_observed_downside_from_regret(self):
        from splatgain.opportunity import opportunity_target,pick
        base,y = torch.zeros(2,6,2),torch.zeros(2,6,2,2)
        base[0,0,0] = 1
        y[0,0,:,1] = 2
        y[0,2,:,0] = 1
        y[1,2,:,0] = 4
        v = opportunity_target(base,y)
        self.assertEqual(v.tolist(),[[3,3,2,2],[4,4,0,0]])
        self.assertEqual(opportunity_target(base,y,y.flip(-1)).sum(),0)
        c = torch.ones(2)
        self.assertEqual(pick(v,c,"regret",.5).tolist(),[1])
        self.assertEqual(pick(v,c,"harm",.5).tolist(),[0])


class NestedChecks(unittest.TestCase):
    def test_inner_and_outer_exclusions(self):
        d = json.loads((ROOT/"oof.json").read_bytes())["episodes"]
        self.assertEqual(len(set(v["tag"] for v in d)),48)
        self.assertEqual(len(set(v["weights"] for v in d)),30)
        for v in d:
            self.assertTrue(set(v["train"]).isdisjoint({v["held"],v["target"]}))
        for name,num in (("focus",120),("gate",30)):
            raw = (ROOT/f"{name}.json").read_bytes()
            d = json.loads(raw)
            self.assertEqual(len(d["fits"]),num)
            for v in d["fits"]:
                self.assertNotIn(v["held"],v["train"])
                for seq in v.get("selection",{}).values():
                    for g in seq:
                        self.assertEqual(len(g),len(set(g)))
                        self.assertTrue(all(0<=j<48 for j in g))
            self.assertNotEqual(sha256(raw).hexdigest(),d["source"])
