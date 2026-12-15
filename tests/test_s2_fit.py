import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from experiments.s2_fit import training, seal, CohortModel


class LockChecks(unittest.TestCase):
    def test_sealed_choices_and_disjoint_rooms(self):
        root = ROOT/"results/s2"
        data = json.loads((root/"decisions.json").read_bytes())
        maps = json.loads((root/"maps.json").read_bytes())["clips"]
        self.assertEqual(len(data["fits"]),90)
        self.assertEqual(len({(k["name"],tuple(k["train"])) for k in data["fits"]}),90)
        for fit in data["fits"]:
            self.assertFalse(set(fit["train"])&set(fit["targets"]))
            self.assertFalse(set(fit["train"])&{"office","meeting","lobby"})
            self.assertEqual(fit["prefixes"],sum(len(maps[k]["events"])//3-1 for k in fit["train"]))
            self.assertEqual(fit["trace"][-1][0],64)
            self.assertTrue(np.isfinite(fit["trace"]).all())
        self.assertEqual(len(data["clips"]["office"]["events"]),6)
        for k,v in data["clips"].items():
            self.assertEqual(v["manifest"],maps[k]["manifest"])
            for i,e in enumerate(v["events"]):
                self.assertEqual(e["after"],3*(i+1))
                self.assertEqual(len(e["choices"]),30)
                for a in e["choices"].values():
                    self.assertEqual(len(a),48)
                    self.assertLessEqual(set(a),set("0123456"))
                for seed in data["seeds"]:
                    x,y = e["choices"][f"coupled_joint_{seed}"],e["choices"][f"veto_{seed}"]
                    self.assertTrue(all(j in ("0",i) for i,j in zip(x,y,strict=True)))


@unittest.skipUnless(torch is not None,"optional PyTorch")
class ArchitectureChecks(unittest.TestCase):
    def test_future_training_rows_only(self):
        data = dict(bonn=dict(features=np.zeros((2,48,3,54),np.float32),
            counts=np.ones((2,48),int),targets=np.broadcast_to(
            np.arange(4,dtype=np.float32),(1,48,2,6,4)).copy()),office={})
        x,c,y = training(data,["bonn"],True)
        self.assertEqual(len(x),1)
        torch.testing.assert_close(y[0,0,0],torch.tensor([2.,3.]))
        with self.assertRaises(ValueError):
            training(data,["office"],False)

    def test_all_masked_and_gradients(self):
        before = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,before)
        torch.set_num_threads(1)
        for kind in ("mlp","attention","coupled"):
            model = CohortModel(kind)
            x = torch.rand(2,48,3,54)
            counts = torch.ones(2,48)
            counts[0] = 0
            result = model(x,counts)
            self.assertFalse(result[0].any())
            result.sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))

    def test_veto(self):
        row = {"choices":{f"coupled_joint_{s}":"1"*48 for s in (11,29,47)}}
        x = torch.zeros(1,48,3,54)
        x[...,0:2] = 1
        x[...,8] = 1
        x[0,0,:,1] = 0
        x[0,1,:,13] = 1
        seal([row],x,torch.ones(1,48))
        self.assertEqual(row["choices"]["veto_11"],"00"+"1"*46)
