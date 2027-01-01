import unittest
from types import SimpleNamespace
import torch

from splatgain.v9_partition import partition, HYP
from splatgain.v10_learn import cross_effect, Joint, loss


class Response(unittest.TestCase):
    def test_full_derivative_minus_self(self):
        torch.manual_seed(3)
        logits=torch.randn(1,4,HYP,3,dtype=torch.double,requires_grad=True)
        utility=torch.randn_like(logits)
        valid=torch.ones(1,4,3,dtype=torch.bool)
        valid[0,3]=False
        state=partition(logits,valid)
        live=valid.any(-1)
        effect=cross_effect(state,utility,live)
        expected=(state.probability[...,1:]*utility).sum(-1)
        for j in range(4):
            rest=expected[:,torch.arange(4)!=j].sum(1)
            obj=(rest*state.camera).sum()
            actual,=torch.autograd.grad(obj,logits,retain_graph=True)
            torch.testing.assert_close(actual[:,j].sum(1),effect[:,j,1:],atol=1.e-12,rtol=0.)
        self.assertFalse(effect[:,3].any())

    def test_no_cross_source(self):
        v=torch.ones(1,1,3,dtype=torch.bool)
        q=torch.randn(1,1,HYP,3)
        effect=cross_effect(partition(q,v),q,v.any(-1))
        self.assertFalse(effect.any())

    def test_identity_with_muted_interaction(self):
        torch.manual_seed(4)
        from splatgain.v9_options import DIM
        v=torch.ones(1,8,3,dtype=torch.bool)
        inputs=torch.randn(1,8,HYP,3)
        p=dict(valid=v,live=v.any(-1),record=torch.randn(*inputs.shape,DIM),initial=inputs)
        a=Joint("joint",48,3,2)
        b=Joint("plain",48,3,2)
        b.load_state_dict(a.state_dict(),strict=True)
        torch.testing.assert_close(a(p,"mute")[-1].logits,b(p)[-1].logits,rtol=0,atol=0)
        self.assertGreater(float((a(p)[-1].logits-b(p)[-1].logits).abs().max().detach()),.001)
        target=torch.zeros(*inputs.shape,5)
        target[...,1]=1
        before=target.clone()
        objective,_=loss(a(p),target,torch.ones_like(inputs,dtype=torch.bool),v)
        objective.backward()
        self.assertTrue(torch.equal(target,before))
        self.assertTrue(torch.isfinite(a.embed[0].weight.grad).all())
