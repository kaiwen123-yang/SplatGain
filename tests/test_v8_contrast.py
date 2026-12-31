"""Check sign, permutation, probability and gradients without a registered query."""
import itertools
import unittest
import torch
from splatgain.v8_contrast import RULES,editor,log_event,message,triplet_loss


class ContrastTests(unittest.TestCase):
    def test_transport_invariants(self):
        g=torch.Generator().manual_seed(1)
        v=torch.randn((2,9,5),generator=g,dtype=torch.double)
        r=torch.randn((2,9,9),generator=g,dtype=torch.double)
        r[:,3]=0.
        p=torch.randperm(9,generator=g)
        y=message(v,r)
        torch.testing.assert_close(y[:,3],torch.zeros_like(y[:,3]))
        torch.testing.assert_close(y,-message(v,-r))
        torch.testing.assert_close(y,message(v+12,r))
        torch.testing.assert_close(y[:,p],message(v[:,p],r[:,p][:,:,p]))
        bound=(v[:,:,None]-v[:,None]).abs().amax(2)
        self.assertTrue((y.abs()<=bound+1.e-9).all())
        self.assertGreater(float((y-message(v,r,"absolute")).abs().max()),.01)

    def test_exact_enumeration(self):
        g=torch.Generator().manual_seed(177)
        z=1.+.30*torch.rand((21,3,2),generator=g,dtype=torch.double)
        d=torch.tensor([1.2,1.,1.15],dtype=torch.double).expand(21,3)
        p=torch.rand((21,3,2),generator=g,dtype=torch.double).softmax(-1)*.86
        total=torch.zeros(21,dtype=torch.double)
        for choice in itertools.product(range(2),repeat=3):
            x=z[:,torch.arange(3),list(choice)]
            f=p[:,torch.arange(3),list(choice)]
            u=((.10-(x-d).abs())/.025).sigmoid()
            v=((x[:,[0,2]]-x[:,1,None]-.1000001)/.025).sigmoid()
            total+=(u*f).prod(-1)*v.prod(-1)
        torch.testing.assert_close(total.log(),log_event(z,p.log(),d),rtol=1.e-12,atol=1.e-12)

    def test_gradients(self):
        torch.manual_seed(1)
        v=torch.randn(1,4,3,dtype=torch.double,requires_grad=True)
        r=torch.randn(1,4,4,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(message,(v,r)))
        d=torch.tensor([[1.2,1.,1.2]],dtype=torch.double)
        z=torch.rand(1,3,2,dtype=torch.double,requires_grad=True)
        p=torch.randn(1,3,2,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(log_event,(z,p,d)))
        depth=d[:,None]
        fields=(depth,None,torch.ones_like(depth))
        idx=torch.tensor([[[0,1,2]]])
        self.assertEqual(float(triplet_loss(fields,fields,depth,idx,torch.zeros(1,1))),0.)

    def test_equal_parameters(self):
        with torch.device("meta"):
            old=editor("bias")
            shapes={k:v.shape for k,v in old.state_dict().items()}
            for mode in RULES:
                model=editor(mode)
                self.assertEqual(shapes,{k:v.shape for k,v in model.state_dict().items()})
                self.assertEqual(sum(p.numel()for p in model.parameters()),42620266)
