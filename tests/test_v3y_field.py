import unittest
import torch
from splatgain.v3y_field import prepare, materialize, support
from splatgain.v3y_influence import Influence
from splatgain.v3w_dense import pack
from splatgain.v3w_field import make


class FieldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(977)
        cls.z = torch.full((8,120,160),1.4)
        cls.z[1:4,:,70:100] -= .02
        cls.z[:,15:32,40:63] = 0.
        cls.rgb = torch.rand(8,120,160,3)*.04+.7
        cls.T = torch.eye(4).repeat(8,1,1)
        cls.T[:,0,3] = torch.arange(8)*.003
        cls.K = torch.tensor([[131.25,0.,79.625],[0.,131.25,59.625],[0.,0.,1.]])
        cls.d = pack(cls.z,cls.rgb,cls.T,cls.K)

    def test_frozen_candidate_equivalence(self):
        reference,_ = make(self.d,stride=3,batch=6)
        actual,twist = materialize(self.d,0,8)
        torch.testing.assert_close(actual,reference)
        self.assertEqual(len(twist),8)
        with self.assertRaises(ValueError):
            materialize(self.d,1,11)

    def test_targets_unread(self):
        t,z,c = self.T.clone(),self.z.clone(),self.rgb.clone()
        t[6:,1,3] += 5.
        z[6:] = 3.
        c[6:] = 0.
        d2 = pack(z,c,t,self.K)
        a = prepare(self.d,1,6)
        b = prepare(d2,1,6)
        for m,n in zip(a,b,strict=True):
            torch.testing.assert_close(m,n)
        self.assertEqual(a[2].shape,(5,19200,3))
        self.assertTrue(a[0].isfinite().all())
        self.assertGreater(float(a[2].abs().sum()),0.)
        _,mask = support(self.d,torch.arange(1,6))
        self.assertEqual(int(mask.sum()),len(a[0]))

    def test_same_weights_can_receive_wrong_locations(self):
        with torch.no_grad():
            net = Influence("attention",48,4).eval()
            x = prepare(self.d,1,6)[2]
            p = materialize(self.d,1,6,net,x,"none")[0]
            q = materialize(self.d,1,6,net,x,"shift")[0]
            self.assertEqual(p.shape,q.shape)
            self.assertGreater(float((p-q).abs().max()),1.e-7)
            with self.assertRaises(ValueError):
                materialize(self.d,1,6,net,x[:3])
