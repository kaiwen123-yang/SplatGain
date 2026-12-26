import unittest
import torch
from splatgain.v3aa_interaction import (Profile,response,interaction,head_bias,local_model,resolve,Interaction,cost)


class TestSignedCoupling(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(842)
        rows = torch.randn(1,192,36,9,dtype=torch.double)
        self.G = rows.transpose(-2,-1)@rows
        q = torch.randn(1,6,6,dtype=torch.double)
        self.S = q.transpose(1,2)@q+2.*torch.eye(6,dtype=torch.double)
        self.t = torch.randn(1,6,dtype=torch.double)*.01

    def test_active_derivative_rank_five(self):
        ctx = Profile(self.S+torch.eye(6,dtype=torch.double),self.S,self.t)
        b = torch.randn(1,6,dtype=torch.double)
        x,lam = ctx.camera(b)
        self.assertGreater(float(lam.min()),0.)
        R = response(ctx.H,ctx.S,ctx.t,x,lam)
        actual = torch.autograd.functional.jacobian(lambda q:ctx.camera(q)[0],b)[0,:,0]
        torch.testing.assert_close(R[0],actual,atol=2.e-10,rtol=1.e-8)
        self.assertEqual(int(torch.linalg.matrix_rank(R[0],atol=1.e-10)),5)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(R).min()),-1.e-12)

    def test_signed_pairs_with_distinct_source_and_target_channels(self):
        p,ctx = local_model(self.G,None,self.S,self.t)
        matrix = interaction(p)[0]
        torch.testing.assert_close(matrix[1],matrix[2].T)
        torch.testing.assert_close(matrix[0],matrix[0].T)
        bias = head_bias(matrix,"signed")
        torch.testing.assert_close(bias[:4],-bias[4:8])
        self.assertFalse(bias.diagonal(dim1=-1,dim2=-2).any())
        self.assertEqual(float(bias[8:].abs().max()),0.)
        self.assertTrue(bias.abs().max()>0.)
        x,a,lam = resolve(p,ctx)
        self.assertLessEqual(float(cost(self.S,self.t,x)),1.e-8)

    def test_matching_weights_and_actual_message_gradient(self):
        features = (self.G.float()[0],torch.randn(192,78),None)
        net = Interaction("signed",48)
        other = Interaction("plain",48)
        other.load_state_dict(net.state_dict())
        q = net(features,self.S,self.t)
        test = net(features,self.S,self.t,intervene="blank")
        control = other(features,self.S,self.t)
        torch.testing.assert_close(test["weights"],control["weights"])
        self.assertGreater(float((q["weights"]-test["weights"]).abs().max().detach()),1.e-7)
        (q["x"].square().sum()+q["a"].square().sum()).backward()
        self.assertTrue(all(v.grad is None or torch.isfinite(v.grad).all() for v in net.parameters()))
        self.assertGreater(float(net.feedback[0].weight.grad.norm()),0.)
        self.assertGreater(float(net.predict[0][-1].weight.grad.norm()),0.)

    def test_missing_raw_support_has_no_cross_talk(self):
        p,ctx = local_model(self.G,None,self.S,self.t*0.)
        self.assertEqual(int(interaction(p).count_nonzero()),0)
        x,a,lam = resolve(p,ctx)
        self.assertFalse(x.any())
