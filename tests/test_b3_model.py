from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from splatgain.b3.model import predict, initialize, objective, select
from splatgain.b2.features import graph


class ReadoutTests(unittest.TestCase):
    def test_no_interaction_and_tie_determinism(self):
        m = np.tile([-1.,0.,1.],16)
        ids = np.arange(48)[::-1]
        edges = np.array([[0,1],[46,47]])
        kept = select(m,edges,None,ids)
        np.testing.assert_array_equal(kept,select(m,edges,np.zeros(2),ids))
        self.assertEqual(len(kept),36)
        np.testing.assert_array_equal(kept[:24],np.arange(24))

    def test_risk_scale_and_permutation(self):
        g = np.random.default_rng(123)
        f = g.normal(size=(1,48,13)).astype("f")
        e,a,_ = graph(g.integers(0,100,(48,2)),g.random(48))
        params = initialize(2207)
        m, pair, l, sign = predict(f,e[None],a[None],params,False)
        p = g.permutation(48)
        moved = predict(f[:,p],np.argsort(p)[e][None],a[None],params,True)
        np.testing.assert_allclose(moved[0],m[:,p]*1.5,rtol=1e-4,atol=1e-4)
        np.testing.assert_allclose(moved[1],pair,rtol=1e-4,atol=1e-4)
        self.assertTrue(np.all(abs(m) < 1.e5))

    def test_zero_mass_and_gradient(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("PyTorch only for training")
        a = torch.tensor([0.,-1.],dtype=torch.float64,requires_grad=True)
        b = torch.tensor([3.,1.],dtype=torch.float64,requires_grad=True)
        pos = torch.tensor([0., .1],dtype=torch.float64)
        neg = torch.tensor([0., .2],dtype=torch.float64)
        target = torch.tensor([0.])
        objective(a,b,target,pos,neg,target).backward()
        self.assertEqual(b.grad[0],0.)
        torch.testing.assert_close(a.grad,(a.sigmoid()-pos-neg)*5000)
        torch.testing.assert_close(b.grad,((pos+neg)*b.sigmoid()-pos)*5000)
