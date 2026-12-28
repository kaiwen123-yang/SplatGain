import unittest
import torch
from splatgain.v5_accept import rollback,discrepancy,alternatives
from splatgain.v5_compete import constraint


class Edits(unittest.TestCase):
    def test_joint_edits_share_owner(self):
        old=torch.zeros(2,14)
        b=dict(field=old,old=torch.tensor([[0,0,1]]),active=torch.ones(1,3,4,dtype=torch.bool),
               eligible=torch.ones(1,3,3,dtype=torch.bool))
        mask=b["active"].clone()
        mask[0,1,0]=False
        mask[0,2,1:]=False
        g=torch.ones(11,14)
        v,n=rollback(b,g,mask)
        self.assertEqual((n,len(v)),(1,8))
        self.assertEqual(v[0].sum(),0.)
        self.assertEqual(v[1].sum(),14.)

    def test_exact_zero(self):
        b=dict(witness=torch.zeros(1,2,3,3),weight=torch.ones(1,2,4,6),
               score=torch.zeros(1,2),xyz=torch.zeros(1,2,4,3),
               origin=torch.zeros(1,3),rays=torch.zeros(1,2,4,3),
               scale=torch.ones(1,2,3),active=torch.ones(1,2,4,dtype=torch.bool),
               eligible=torch.ones(1,2,3,dtype=torch.bool))
        raw=torch.zeros(1,2,4,11)
        b["witness"][...,0]=1.
        q,_=constraint(b,raw)
        self.assertEqual(q.sum(),0.)
        b["witness"][...,0]=0.
        q,_=constraint(b,raw)
        self.assertGreater(q.sum(),0.)
        b["eligible"].zero_()
        q,_=constraint(b,raw)
        self.assertEqual(q.sum(),0.)

    def test_correct_pixel_protection(self):
        truth=torch.tensor([2.,2.,2.,2.,0.])
        x=torch.zeros(5,4)
        x[:,3]=torch.tensor([2.,1.8,2.2,2.,2.])
        alpha=torch.ones(5,1)
        alpha[3]=0
        good,cost=discrepancy(x,alpha,torch.zeros(5,3),truth)
        self.assertEqual(good.tolist(),[True,False,False,False,False])
        self.assertGreater(cost[1],cost[2])
        self.assertEqual(cost[4],0.)

    def test_source_alone_cannot_validate(self):
        p=torch.zeros(7,2,4,3)
        p[...,2]=2
        b=dict(xyz=p,origin=torch.zeros(7,3),active=torch.ones(7,2,4,dtype=torch.bool),
               weight=torch.ones(7,2,4,6))
        reward=torch.zeros(7,5,5)
        reward[0]=1
        V=torch.eye(4)[None].repeat(7,1,1)
        K=torch.eye(3)
        gate,own,_=alternatives(b,reward,V,K)
        self.assertFalse(bool(gate.any()))
        self.assertTrue(bool(own[0].all()))
        reward[1:3]=1
        gate,_,_=alternatives(b,reward,V,K)
        self.assertTrue(bool(gate.all()))
