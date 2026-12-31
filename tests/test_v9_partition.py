"""Finite star partition, force cross-derivative and physical write consistency."""
from itertools import product
import unittest
import torch
from splatgain.v9_partition import (partition,group,restore,pack,decide,supervised,Editor,
                                     HYP,DIM,TYPES,JITTER)


class ExactTest(unittest.TestCase):
    def case(self):
        torch.manual_seed(123)
        s=torch.randn((1,3,HYP,3),dtype=torch.double)
        s[:,:,:,0]=s[:,:,:1,0].clone()
        v=torch.tensor([[[1,1,1],[0,1,0],[1,0,0]]],dtype=torch.bool)
        return s,v

    def test_exhaustive(self):
        s,v=self.case()
        result=partition(s,v)
        prob=s.new_zeros(3,4)
        motion=s.new_zeros(HYP)
        for i,(dx,dy)in enumerate(JITTER):
            for actions in product(range(4),(0,2),(0,1)):
                energy=sum(s[0,j,i,a-1]for j,a in enumerate(actions)if a)
                weight=torch.exp(torch.as_tensor(energy-.5*(dx*dx+dy*dy)/1.5**2,dtype=s.dtype))
                motion[i]+=weight
                for j,a in enumerate(actions):
                    prob[j,a]+=weight
        torch.testing.assert_close(prob/motion.sum(),result.action[0],atol=1.e-12,rtol=1.e-12)
        torch.testing.assert_close(motion/motion.sum(),result.camera[0],atol=1.e-12,rtol=1.e-12)
        for i in range(3):
            valid=v.clone()
            valid[:,i]=False
            q=partition(s,valid)
            torch.testing.assert_close(q.camera,result.cavity[:,i],atol=1.e-12,rtol=1.e-12)

    def test_response(self):
        s,v=self.case()
        v[:]=True
        gu=s.new_zeros(3,requires_grad=True)
        def prob(g):
            return partition(s+g[None,:,None,None]*s.new_tensor([0.,1.,1.]),v).action[0,:,2:].sum(-1)
        G=torch.autograd.functional.jacobian(prob,gu)
        a=partition(s,v)
        outside=~torch.eye(3,dtype=torch.bool)
        torch.testing.assert_close(G[outside],a.derivative[0][outside],rtol=1.e-12,atol=1.e-12)
        p=prob(gu)
        torch.testing.assert_close(G.diag(),p*(1.-p),rtol=1.e-12,atol=1.e-12)
        self.assertGreater(float(G[outside].abs().max()),.001)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(a.derivative[0]).min()),-1.e-12)

    def test_exclusion(self):
        s,v=self.case()
        a=partition(s,v)
        s[0,1,0,1]+=8.
        b=partition(s,v)
        torch.testing.assert_close(a.cavity[0,1],b.cavity[0,1])
        self.assertFalse(torch.allclose(a.camera,b.camera))

    def test_grouped_training(self):
        torch.manual_seed(81)
        n=9
        owner=torch.tensor([2,3,3,2,2,6,2,3,6])
        valid=torch.ones(n,3,dtype=torch.bool)
        valid[1]=torch.tensor([True,False,False])
        q=torch.rand(n,HYP,3,5)
        q[:,:,0]=q[:,:1,0].clone()
        x=torch.rand(n,HYP,3,DIM)
        packet=pack(dict(valid=valid,owner=owner,x=x,obs=q))
        ids,live,_=group(valid,owner)
        self.assertTrue(torch.equal(restore(ids,ids,live),torch.arange(n)))
        for kind in TYPES:
            net=Editor(kind,width=24,heads=3,depth=2)
            states=net(packet)
            chosen,turn,score,alt=decide(states[-1],packet)
            self.assertTrue(chosen[1]in (0,1))
            for i in owner.unique():
                self.assertEqual(int(turn[owner==i].unique().numel()),1)
            loss,measures=supervised(states,q[ids],packet["valid"])
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertGreater(net.embed[0].weight.grad.norm(),0.)
            self.assertGreater(net.return_message.weight.grad.norm(),0.)
            if kind=="conditional":
                self.assertGreater(net.blocks[-1].scale.grad.norm(),0.)


if __name__=="__main__":
    unittest.main()
