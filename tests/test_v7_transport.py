import unittest
import torch
from splatgain.v7_transport import identity,solid_pool,resolve,analytic,prediction


class Transport(unittest.TestCase):
    def bank(self):
        f=torch.ones(6,14)*.5
        f[:,3:7]=torch.tensor([1.,0.,0.,0.])
        mask=torch.tensor([[[1,1,1,1],[1,1,0,0]],[[1,1,1,1],[1,1,0,0]]],dtype=torch.bool)
        ids=torch.tensor([[[0,0,2,3],[0,0,0,0]],[[0,0,4,5],[1,1,0,0]]])
        return dict(n=2,field=f,mask=mask,slots=ids,lower=f[:,10]*.2,upper=f[:,10]*1.5)

    def test_equal_camera_influence(self):
        o=self.bank()
        values=torch.tensor([[1.,3.],[8.,13.]])[...,None].expand(2,2,4)
        means=solid_pool(values,o["mask"],identity(o))
        torch.testing.assert_close(means[:,0],torch.tensor([5.,13.,5.,13.,1.,1.,8.,8.]))

    def test_non_overlapping_old_actions(self):
        o=self.bank()
        lookup=identity(o)
        sites=(torch.tensor([0,2]),torch.tensor([1,3]))
        v=torch.randn(2,2,4)
        field,c=resolve(o,lookup,sites,v)
        self.assertEqual(len(field),6)
        self.assertEqual(c["old"],1)
        self.assertEqual(int((field[:2,10]!=.5).sum()),1)
        rejected,c=resolve(o,lookup,sites,-torch.ones_like(v),mode="positive")
        torch.testing.assert_close(rejected,o["field"][:2])
        self.assertEqual(sum(c.values()),0)

    def test_empty_evidence(self):
        x=torch.zeros(3,7,4,73)
        self.assertEqual(float(analytic(x).abs().sum()),0.)
        self.assertEqual(float(prediction(x[...,:11]).abs().sum()),0.)


if __name__=="__main__":
    unittest.main()
