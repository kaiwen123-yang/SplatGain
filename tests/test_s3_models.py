from collections import Counter
import json
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None,"requires PyTorch")
class Models(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(337)
        self.x = torch.rand(3,48,3,54)
        self.c = torch.randint(0,4,(3,48))
        self.c[0] = 0
        self.c[1] = 0
        self.c[1,11] = 1
        self.c[2,0:3] = 1

    def test_no_ablation_is_identical(self):
        from splatgain.cohort import CohortModel
        from splatgain.contextual import Remove
        ref = CohortModel("coupled")
        other = Remove("none")
        other.load_state_dict(ref.state_dict())
        self.assertTrue(torch.equal(ref(self.x,self.c),other(self.x,self.c)))
        for name in ("feedback","spatial","conflict","reliability","agree","diagonal"):
            out = Remove(name)(self.x,self.c)
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(torch.count_nonzero(out[0]),0)

    def test_zero_gate_is_exact_local_model_and_gets_gradients(self):
        from splatgain.cohort import CohortModel
        from splatgain.contextual import Gated
        torch.manual_seed(3)
        ref = CohortModel("mlp")
        torch.manual_seed(3)
        m = Gated()
        out = m(self.x,self.c)
        self.assertTrue(torch.equal(out,ref(self.x,self.c)))
        self.assertTrue(torch.equal(out,m(self.x,self.c,"wrong")))
        out.sum().backward()
        self.assertTrue(torch.isfinite(m.gate.grad).all())
        self.assertGreater(m.gate.grad.abs().sum().item(),0.)

    def test_neighbour_change_only_propagates_over_messages(self):
        from splatgain.contextual import Gated
        m = Gated()
        with torch.no_grad():
            m.gate.fill_(.3)
            v = self.x.clone()
            v[2,1] *= 3.
            for route in ("off","self"):
                self.assertTrue(torch.equal(m(self.x,self.c,route)[2,0],m(v,self.c,route)[2,0]))
            self.assertFalse(torch.equal(m(self.x,self.c)[2,0],m(v,self.c)[2,0]))
            self.assertTrue(torch.isfinite(m(self.x,self.c)).all())

    def test_mean_and_robust_optima_differ(self):
        from splatgain.contextual import objective
        # With probability .1 the gain is 10. Mean is 1, Huber optimum is .5/9.
        y = torch.zeros(10,dtype=torch.float64)
        y[0] = 10.
        for kind,p in (("poisson",1.),("square",1.),("huber",.5/9)):
            t = torch.tensor(p,dtype=y.dtype,requires_grad=True)
            objective(t.expand_as(y),y,kind).backward()
            self.assertAlmostEqual(t.grad.item(),0.,places=7)


class Sealed(unittest.TestCase):
    def test_control_and_folds(self):
        base = Path(__file__).resolve().parents[1]/"results"
        r = json.loads((base/"s3/fits.json").read_bytes())
        s = json.loads((base/"s2/factorial.json").read_bytes())["clips"]
        self.assertEqual(Counter(v["design"] for v in r["fits"]),{k:12 for k in r["designs"]})
        self.assertEqual(len(r["fits"]),300)
        self.assertEqual(len({(v["design"],v["seed"],v["held"]) for v in r["fits"]}),300)
        for v in r["fits"]:
            self.assertEqual(set(v["train"]),set(r["clips"])-{v["held"]})
        for n,c in r["clips"].items():
            for a,b in zip(c["events"],s[n]["events"],strict=True):
                self.assertEqual(a["cohort_hash"],b["cohort_hash"])
                self.assertEqual(len(a["choices"]),83)
                for k in ("mlp","coupled"):
                    for seed in r["seeds"]:
                        self.assertEqual(a["choices"][f"{k}_{seed}"],b["choices"][f"{k}_aligned_{seed}"])
