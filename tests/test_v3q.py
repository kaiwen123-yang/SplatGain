"""Counterfactual context, exact assignment, step rejection and gradients."""
import os,unittest
from unittest.mock import patch
import torch,numpy as np
from splatgain.v3q_learn import Operator,profile
from splatgain.v3q_policy import allocate,subset,charge,accept_gain
from splatgain.v3p_solve import initial
from splatgain.v3p_rays import G,K


class Mechanics(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(26)
        q=torch.randn(G,K,12,10)*.02
        q[...,:6]=q[:,:1,:,:6].clone()
        q[...,9]=q[:,:1,:,9].clone()
        q[:,:4,:,7]=0.
        self.f=dict(features=torch.randn(G,326),moment=q.transpose(2,3)@q,allow=torch.tensor(1.),
                    legal=torch.ones(G,K,dtype=torch.bool),metric=torch.rand(G,K,2))

    def test_cost_upper_bound_even_and_odd_splits(self):
        rng=np.random.default_rng(76)
        for n in range(22):
            v=torch.full((G,K),-2.)
            v[:n,4]=10.
            keep=allocate(v,self.f['legal'],True)
            self.assertEqual(charge(keep),n*3)
            final=subset(keep,torch.tensor(rng.normal(size=G)),True)
            self.assertLessEqual(charge(final),48)
            self.assertTrue(((final==keep)|(final<0)).all())

    def test_all_refused_when_harmful(self):
        legal=self.f['legal']
        score=-torch.ones(G,K)
        proposal=allocate(score,legal,True)
        self.assertEqual(charge(proposal),0)
        fixed=allocate(score,legal)
        self.assertEqual(charge(fixed),64)
        self.assertEqual(charge(subset(fixed,-torch.ones(G),True)),0)
        self.assertEqual(charge(subset(fixed,-torch.ones(G))),48)

    def test_exact_optimum_at_equal_total_cost(self):
        rng=np.random.default_rng(412)
        for _ in range(5):
            q=rng.normal(size=(G,K))
            legal=rng.uniform(size=(G,K))>.3
            for optional in [False,True]:
                result=allocate(torch.tensor(q),torch.tensor(legal),optional).numpy()
                calc=np.full(65,-np.inf)
                calc[0]=0.
                toll=.01 if optional else 0.
                for row,flag in zip(q,legal,strict=True):
                    old=calc.copy()
                    for a in np.where(flag)[0]:
                        cost=2+int(a>=4)
                        calc[cost:]=np.maximum(calc[cost:],old[:-cost]+row[a]-toll)
                i=np.flatnonzero(result>=0)
                self.assertAlmostEqual((q[i,result[i]]-toll).sum(),max(calc) if optional else calc[-1],places=7)

    def test_interaction_disappears_under_pose_lock(self):
        f=dict(self.f,allow=torch.tensor(0.))
        v,u,p,msg=profile(f,torch.rand(G,9),initial(f))
        torch.testing.assert_close(p,torch.zeros_like(p))
        torch.testing.assert_close(msg[:,:,3],torch.zeros(G,K))
        torch.testing.assert_close(msg[:,:,1],torch.zeros(G,K))

    def test_same_anchor_subtraction(self):
        f=self.f
        y,u,p,m=profile(f,torch.rand(G,9),initial(f))
        a=m[:,:4,0].argmax(1)
        torch.testing.assert_close(m[:,:,2]+m[:,:,3],y-y.gather(1,a[:,None]))
        self.assertTrue((m[:,:,3].abs()>1.e-9).any())

    def test_camera_cannot_gain_by_losing_hits(self):
        sides=torch.arange(40)//10
        good=torch.ones(40,dtype=torch.bool)
        near=torch.zeros_like(good)
        base=(torch.ones(40)*.05,good,near,good)
        improved=(torch.ones(40)*.03,good,near,good)
        self.assertGreater(accept_gain(base,improved,sides),0.)
        bad=good.clone();bad[3]=False
        for trial in [(improved[0],bad,near,good),(improved[0],good,~bad,good),(improved[0],good,near,bad)]:
            self.assertLess(accept_gain(base,trial,sides),0.)

    def test_network_and_mlp_have_equal_parameters(self):
        a=Operator('joint',48,4,4)
        b=Operator('mlp',48,4,4)
        self.assertEqual(sum(q.numel() for q in a.parameters()),sum(q.numel() for q in b.parameters()))
        for net in (a,b):
            value,par,parts,pose,effects=net(self.f)
            (value.square().mean()+pose.square().sum()).backward()
            for layer in [net.precision[-1],net.transport,net.effects[-1]]:
                self.assertGreater(float(layer.weight.grad.norm()),0.)
                self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_causal_packet_rejects_counterfactual_input(self):
        with patch.dict(os.environ,{'DATA':'.'}):
            from experiments.v3p_act import exposed
        actions=torch.full((G,),-1,dtype=torch.long)
        actions[3:6]=torch.tensor([3,4,5])
        obs=exposed(actions,torch.rand(G,2))
        self.assertEqual(int(obs[:,:,0].sum()),3)
        self.assertEqual(int(obs[:,:,0].max()),1)
        self.assertFalse(obs[obs[:,:,0]==0].any())


if __name__=='__main__':unittest.main()
