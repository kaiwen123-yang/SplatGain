from hashlib import sha256
import json
from pathlib import Path
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None,"PyTorch")
class Physics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(191)
        torch.set_num_threads(1)
        self.x = torch.rand(2,48,3,54)
        self.c = torch.ones(2,48,dtype=torch.long)
        self.c[0] = 0
        self.local = torch.rand(2,48,15)
        self.edges = torch.rand(2,48,48,2)

    def test_direction_and_mask(self):
        from splatgain.rayrisk import routing
        valid = self.c>0
        e = torch.zeros_like(self.edges)
        e[1,1,2,0] = 1
        p = routing(e,valid,"physical").softmax(-1)
        self.assertTrue(torch.isfinite(p).all())
        self.assertEqual(p[1,1,2],.5)
        self.assertEqual(p[1,2,1],0.)
        self.assertTrue(torch.equal(p[0],torch.eye(48)))
        r = routing(e,valid,"reverse").softmax(-1)
        self.assertEqual(r[1,2,1],.5)

    def test_rewiring_preserves_every_row_and_self(self):
        from splatgain.rayrisk import routing
        self.c[1,::3] = 0
        forward,wrong = [routing(self.edges,self.c>0,k).softmax(-1) for k in ("physical","wrong")]
        self.assertFalse(torch.equal(forward,wrong))
        torch.testing.assert_close(forward.sort().values,wrong.sort().values)
        torch.testing.assert_close(forward.diagonal(dim1=1,dim2=2),wrong.diagonal(dim1=1,dim2=2))

    def test_feasibility_locality_and_event_prices(self):
        from splatgain.rayrisk import RayRisk,utility,feasible
        for k in ("physical","local"):
            m = RayRisk(k)
            pred = m(self.x,self.c,self.local,self.edges)
            self.assertTrue(torch.isfinite(pred).all())
            self.assertEqual(pred[0].sum(),0.)
            self.assertEqual(pred[...,~feasible()].sum(),0.)
            torch.testing.assert_close(utility(pred)-utility(pred,2.),pred[...,3])
            self.assertEqual(sum(v.numel() for v in m.parameters()),95940)
            a = m(self.x,self.c,self.local,self.edges)[1,1]
            other = self.x.clone()
            other[1,2] *= 10
            b = m(other,self.c,self.local,self.edges)[1,1]
            self.assertEqual(torch.equal(a,b),k=="local")

    def test_right_censoring_cannot_become_negative_labels(self):
        from experiments.s4_fit import targets
        proxy = np.ones((2,48,2,6,4))
        y = np.ones((2,48,4,6,2,6))
        seen = np.ones((2,4),bool)
        seen[1,2:] = False
        y[1,:,2:] = 200.
        np.testing.assert_allclose(targets(proxy,y,seen,"long"),1.)
        np.testing.assert_allclose(targets(proxy,y,seen,"two"),3.)
        seen[0,1] = False
        with self.assertRaises(ValueError):
            targets(proxy,y,seen,"single")

    def test_layer_partition_and_readout(self):
        from splatgain.layer_attention import split_states,LayerAttention
        x = self.x.clone()
        x[...,0] = 10.
        s = split_states(x)
        torch.testing.assert_close(s[...,0].sum(-1),x[...,0])
        torch.testing.assert_close(s[...,1:7].sum(-2),s[...,7:].sum(-2))
        for mode in ("query","pool","ordered"):
            m = LayerAttention(mode)
            a = m(x,self.c)
            self.assertEqual(a.shape,(2,48,6,6))
            self.assertTrue(torch.isfinite(a).all())
            self.assertEqual(a[0].sum(),0)
            self.assertFalse(torch.equal(a,m(x,self.c,route="wrong")))


class Record(unittest.TestCase):
    def test_all_seeds_and_paired_results(self):
        root = Path(__file__).resolve().parents[1]/"results"
        for src,scored,total,paths in (("fits","scores",240,100),("layers","layers_scores",72,64)):
            raw = (root/f"s4/{src}.json").read_bytes()
            fit = json.loads(raw)
            result = json.loads((root/f"s4/{scored}.json").read_bytes())
            self.assertEqual(sha256(raw).hexdigest(),result["source"])
            self.assertEqual(len(fit["fits"]),total)
            self.assertEqual(len({(v["held"],v["seed"],v["design"]) for v in fit["fits"]}),total)
            for v in fit["fits"]:
                self.assertEqual(set(v["train"]),set(fit["clips"])-{v["held"]})
            for n,item in result["clips"].items():
                for clock in ("arrival","final"):
                    s = item[clock]
                    self.assertEqual(len(s),paths)
                    for k,v in s.items():
                        a = v["total"]
                        self.assertEqual(sum(a[:4]),sum(s["keep"]["total"][:4]))
                        self.assertEqual(a[1]-s["keep"]["total"][1],a[5]-a[6])
                        self.assertEqual(v["correct10"][-1],item["final"][k]["correct10"][-1])

    def test_held_calibration_and_edge_only_control(self):
        root = Path(__file__).resolve().parents[1]/"results/s4"
        raw = (root/"fits.json").read_bytes()
        checks = json.loads((root/"calibration.json").read_bytes())
        self.assertEqual(checks["decisions"],sha256(raw).hexdigest())
        for n,items in checks["clips"].items():
            y = items["physical_11"]["observed"]
            for v in items.values():
                self.assertEqual(v["observed"],y)
                self.assertTrue(np.isfinite(v["absolute"]).all())
        for v in json.loads(raw)["fits"]:
            if v["design"]=="local":
                self.assertEqual(np.sum(np.array(v["drift"])[:,0]),0)
