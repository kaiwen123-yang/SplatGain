import unittest
from unittest.mock import patch
import torch
from splatgain.v3z_layer import features,predicted,Revising


class TestFiniteFeedback(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(44)
        self.rows = torch.randn(192,30,9)
        self.G = self.rows.transpose(-1,-2)@self.rows
        self.x = torch.randn(192,78)

    def test_forecast(self):
        c,a = torch.randn(6),torch.rand(192,2)
        r = self.rows
        target = r[...,8]-r[...,:6]@c-(r[...,6:8]@a[...,None])[...,0]
        torch.testing.assert_close(predicted(self.G,c,a),target.square().sum(1),atol=2.e-4,rtol=1.e-5)
        self.assertEqual(features(self.G,self.x).shape,(192,125))

    def test_message_and_controls(self):
        evidence = (torch.ones(192),torch.zeros(192,3),torch.zeros(192,5))
        with patch("splatgain.v3z_layer.inspect",return_value=evidence):
            args = (None,(self.G,self.x,None))
            model = Revising("attention",48,4)
            x,a,v = model(*args)
            (x.square().sum()+a.sum()).backward()
            self.assertGreater(float(model.msg[0].weight.grad.norm()),0.)
            self.assertTrue(torch.isfinite(model.heads[0][-1].weight.grad).all())
            with torch.no_grad():
                base = Revising("external",48,4).eval()
                torch.testing.assert_close(base(*args)[0],base(*args,intervene="blind")[0])
                shifted = model(*args,intervene="shift")[0]
                self.assertFalse(torch.allclose(x,shifted))
                self.assertLessEqual(int((a>0).sum(0).max()),48)
