"""Allocation parity, sparse depth support, exact sender identity and counterfactual masking."""
from unittest import TestCase
from unittest.mock import patch
import torch
import os
import numpy as np


class Allocation(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with patch.dict(os.environ,{'DATA':'.','PREV':'.','V3O':'.','COR':'.'}):
            from experiments import v3p_flex
            cls.policy=v3p_flex

    def test_spend_and_withdraw(self):
        for children in range(0,21,2):
            raw=torch.full((102,6),-100.)
            raw[:,0]=1.
            raw[:children,4]=10.
            a=self.policy.choose(raw,torch.ones_like(raw,dtype=torch.bool))
            self.assertEqual(int((a>=4).sum()),children)
            self.assertEqual(int(2*(a>=0).sum()+(a>=4).sum()),64)
            b=self.policy.retain(a,torch.randn(102))
            self.assertTrue(((a==b)|(b<0)).all())
            self.assertEqual(int(2*(b>=0).sum()+(b>=4).sum()),48)

    def test_allocate_against_dynamic_program(self):
        rng=np.random.default_rng(104)
        for _ in range(10):
            values=rng.normal(size=(102,6))
            legal=rng.uniform(size=(102,6))>.2
            a=self.policy.choose(torch.from_numpy(values),torch.from_numpy(legal)).numpy()
            picked=np.where(a>=0)[0]
            dp=np.full(65,-np.inf)
            dp[0]=0.
            for x,m in zip(values,legal,strict=True):
                previous=dp.copy()
                for j in np.where(m)[0]:
                    weight=2+int(j>=4)
                    dp[weight:]=np.maximum(dp[weight:],previous[:-weight]+x[j])
            self.assertAlmostEqual(dp[-1],values[picked,a[picked]].sum(),places=8)
            self.assertTrue(legal[picked,a[picked]].all())

    def test_no_motion_without_spatial_support(self):
        d=np.array([.002,0.,0.,0.,0.,0.])
        side=np.repeat(np.arange(4),10)
        A=np.zeros((40,6))
        A[:,0]=1.
        self.assertFalse(self.policy.admit(None,d))
        self.assertTrue(self.policy.admit((A,np.ones(40)*.005,side),d))
        self.assertFalse(self.policy.admit((A,np.where(side<=1,-.01,.005),side),d))

    def test_actual_neighbor_count_not_padded(self):
        from types import SimpleNamespace
        from experiments.v3p_board import image
        frame=SimpleNamespace(K=np.eye(3),pose=np.eye(4),size=(120,160))
        v=dict(T=torch.eye(4),lens=torch.tensor([1.,1.,0.,0.]),uv=torch.zeros(1,4,2))
        for k in [0,1,6,15,16]:
            q=torch.zeros(17,19)
            q[:,2]=-1.
            q[:k,2]=1.
            q[:,3:12]=torch.eye(3).flatten()
            z=image(q,frame,np.zeros((1,2)),v)
            self.assertTrue(torch.isfinite(z).all())
            self.assertAlmostEqual(float(z[0,0,4]),1.-.5**k,places=6)
