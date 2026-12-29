"""The teacher is visible only inside the auxiliary training objective."""
import unittest
import torch
from splatgain.v7_executed import Executed,describe,supervision,MODES
from splatgain.v7_countervalue import Consequences,preview
from splatgain.v7_observed_net import solve
from test_v7_countervalue import problem


class TestExecution(unittest.TestCase):
    def test_matching_basis(self):
        b,y=problem()
        raw=torch.randn(1,3,64,24)*.04
        result=preview(b,raw,solve(raw,b))
        change=result["change"].flatten(-2)
        torch.testing.assert_close(describe(b,change),result["forecast"])
        torch.manual_seed(791)
        old=Consequences("joint",96)
        reference=old(b)
        for mode in ("joint","linear","misaligned"):
            torch.manual_seed(791)
            model=Executed(mode,96)
            self.assertEqual(list(model.state_dict()),list(old.state_dict()))
            observed=model(b)
            for k in ("pose","old","birth","values"):
                torch.testing.assert_close(reference[k],observed[k])
            with self.assertRaises(ValueError):
                model(dict(b,change=change))

    def test_training_target(self):
        b,y=problem()
        y["linear"]=torch.zeros((*y["y"].shape,8))
        y["exact"]=y["linear"].clone()
        y["exact"][...,2::2,1]=.9
        y["exact"][...,1::2,4]=-.65
        logits=y["exact"].clone().requires_grad_()
        loss=supervision(logits,y,b,"joint")
        self.assertLess(float(loss.detach()),float(supervision(logits,y,b,"misaligned").detach()))
        for mode in MODES:
            out=supervision(logits,y,b,mode)
            self.assertTrue(torch.isfinite(torch.autograd.grad(out,logits)[0]).all())
        b["trust"].zero_()
        self.assertEqual(float(supervision(logits,y,b,"outer").detach()),0.)


if __name__=="__main__":
    unittest.main()
