"""Unit checks for actor masks, exact marginal accounting and the sensor-only graph."""
import unittest
import itertools
import torch
from splatgain.v7_countervalue import allocation,alternatives,Consequences,objective,KINDS


def problem():
    torch.manual_seed(10037)
    dims=(1,3,64)
    def data(*t):
        return torch.randn(*dims,*t)*.08
    def target(*args):
        return torch.rand(*dims,*args)
    b=dict(levels=data(16),views=data(8,59),render=data(5),camera=data(2,6),previous=data(2,8),
        insert=data(2,2),trust=target()>.08,measurement=data(20),correction=torch.rand(1,6)*.1,
        links=torch.rand(1,12)*.08,curvature=torch.eye(6)[None])
    b["levels"][...,2]=1.
    b["levels"][...,5]=1.45
    b["views"][...,0]=1.
    b["render"][...,3]+=1.15
    b["render"][...,4]+=.7
    b["measurement"][...,8]=1.
    y=dict(y=1.+target()*.35,contributions=target(3)*.075,registration=target()*.016,
         pose=torch.rand(1,6)*.3,center=target()>.85,sides=target()>.8,label=torch.randint(-1,3,dims))
    return b,y


class Countervalue(unittest.TestCase):
    def test_allocation(self):
        x=torch.randn(52,8,dtype=torch.double)
        total=torch.zeros(52,3,dtype=torch.double)
        for order in itertools.permutations(range(3)):
            prev=0
            for i in order:
                now=prev|(1<<i)
                total[:,i]+=x[:,now]-x[:,prev]
                prev=now
        torch.testing.assert_close(total/6.,allocation(x))
        torch.testing.assert_close(allocation(x).sum(-1),x[:,7]-x[:,0])
        torch.testing.assert_close(allocation(x+2.),allocation(x))
        self.assertRaises(ValueError,allocation,x[:,:7])

    def test_linear(self):
        x=torch.randn(7,3,2,dtype=torch.double)
        y=alternatives(x)
        torch.testing.assert_close(y[:,0],x[:,0]*0.)
        torch.testing.assert_close(y[:,7],x.sum(1))
        torch.testing.assert_close(allocation(y.transpose(1,2)),x.transpose(1,2))

    def test_graph(self):
        b,y=problem()
        setups=[]
        for kind in KINDS:
            torch.manual_seed(381)
            net=Consequences(kind,96)
            setups.append(torch.cat([p.detach().flatten()for p in net.parameters()]))
            out=net(b)
            loss,items=objective(out,y,"mixed")
            self.assertTrue(items.isfinite().all())
            loss.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()for p in net.parameters()))
            self.assertGreater(float(net.value[-1].weight.grad.norm()),0.)
            self.assertEqual(out["old"].shape,(1,3,8))
            self.assertEqual(out["birth"].shape,(1,3,64))
            self.assertTrue((out["birth"][~b["trust"]]==0).all())
        for p in setups[1:]:
            self.assertTrue(torch.equal(p,setups[0]))
        self.assertRaises(ValueError,net,dict(b,label=y["label"]))

    def test_masked_controls(self):
        b,y=problem()
        net=Consequences("joint",96)
        with torch.no_grad():
            for variant,k in (("nopose","pose"),("noold","old"),("nobirth","birth")):
                self.assertEqual(float(net(b,variant)[k].abs().sum()),0.)
            b["trust"].zero_()
            out=net(b)
            loss,stats=objective(out,y,"real")
            self.assertTrue(stats.isfinite().all()and torch.isfinite(loss))
            self.assertEqual(float(out["step"].abs().sum()),0.)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
