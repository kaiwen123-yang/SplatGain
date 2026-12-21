import unittest
import torch
from splatgain.v3u_learn import Continuous,choose,learn,objective,scores

class Opportunity(unittest.TestCase):
    def test_allowed_and_single(self):
        valid=torch.tensor([[1,1,1,1,1,1,1,0],[1,0,0,0,0,0,0,0]],dtype=torch.bool)
        v=torch.tensor([[0.,.1,.2,.3,.4,.6,.5,100.]]*2)
        self.assertEqual(choose(v,valid)[0].tolist(),[5,0])
        self.assertEqual(choose(v,valid,variant='single')[0].tolist(),[4,0])
        self.assertEqual(choose(v,valid,tau=.7)[0].tolist(),[0,0])

    def test_competition_and_gradients(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        y=torch.zeros(2,8,2,2,5)
        y[...,3]=100
        y[:,1,:,0,0]=2
        y[:,2,:,1,1]=1
        self.assertGreater(float(objective(y)[0,1]),0)
        self.assertLess(float(objective(y)[0,2]),0)
        z=dict(x=torch.randn(2,6,344),valid=torch.ones(2,6,dtype=torch.bool),
               edges=torch.zeros(2,3,6,6),cam=torch.zeros(2,13),action=torch.randn(2,8,6,24),
               cue=torch.rand(2,6,24),impact=torch.rand(2,6,12),overlap=torch.rand(2,6,6),
               eligible=torch.ones(2,8,dtype=torch.bool))
        z['eligible'][:,7]=False
        counts=set()
        for a in ('joint','pool','blind','local','noregret'):
            net=Continuous(a,48,4)
            counts.add(sum(p.numel() for p in net.parameters()))
            result=net(z)
            v=scores(result,a)
            self.assertTrue((v[:,0]==0).all())
            loss=learn(result,y,z['eligible'],a)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(net.blocks[0].qkv.weight.grad).all())
            changed=dict(z,action=z['action'].clone())
            changed['action'][:,7]*=-10
            q=scores(net(changed),a)
            self.assertTrue(torch.allclose(v[:,:7],q[:,:7],atol=1.e-5))
        self.assertEqual(len(counts),1)
