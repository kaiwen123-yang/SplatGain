"""Regression tests for the post-hoc screen and for conditioned local back-substitution."""
from unittest import TestCase
from unittest.mock import patch
import os,numpy as np,torch
from types import SimpleNamespace


class Extra(TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ,{'DATA':'.','VP':'.','COR':'.','PREV':'.','V3O':'.'}):
            from experiments import v3q_sight
        cls.sight=v3q_sight

    def test_rejects_hidden_subgroup_damage(self):
        i=torch.arange(4)
        none=torch.zeros(4,dtype=torch.bool)
        raw=(torch.tensor([.04,.08,.08,.09]),i,none)
        changed=i.clone()
        changed[0]=5
        trial=(torch.tensor([.05,.02,.02,.02]),changed,none)
        self.assertFalse(self.sight.safe(raw,trial))
        self.assertTrue(self.sight.safe(raw,(trial[0],i,none)))

    def test_depth_boundaries_and_false_foreground(self):
        idx=torch.arange(4)
        zero=torch.zeros(4,dtype=torch.bool)
        raw=(torch.tensor([.10,.08,.14,.20]),idx,zero)
        self.assertTrue(self.sight.safe(raw,raw))
        wrong=(torch.tensor([.11,.01,.11,.11]),idx,zero)
        self.assertFalse(self.sight.safe(raw,wrong))
        self.assertFalse(self.sight.safe(raw,(raw[0]*.9,idx,~zero)))

    def test_pose_disallowed_without_witness(self):
        self.assertIsNone(self.sight.screen(None,None,None))

    def test_freezing_a_block_restores_neutral_pose(self):
        from splatgain.v3p_rays import K,G
        from splatgain.v3p_solve import realize
        m=torch.eye(10).repeat(G,K,1,1)
        m[:,:,2,9]=m[:,:,9,2]=.1
        m[:,:,0,8]=m[:,:,8,0]=.05
        packet=SimpleNamespace(inputs=dict(moment=m,legal=torch.ones(G,K,dtype=torch.bool),allow=torch.tensor(1.)),
            x=dict(p=torch.ones(204,19),ids=torch.arange(204)),axes=torch.ones(G,3),restore=torch.zeros(G,2,dtype=torch.bool),
            values=torch.zeros(G,K,3,19))
        plan=torch.full((G,),-1,dtype=torch.long)
        plan[:6]=4;plan[6:21]=0
        params=torch.zeros(G,9)
        a=realize(packet,plan,params,True)
        b=realize(packet,plan,params,force_pose=torch.zeros(6))
        c=self.sight.gated(packet,'sight',plan,params,None)
        for key in ['points','shift','growth','pose']:
            torch.testing.assert_close(a[key],b[key])
            torch.testing.assert_close(a[key],c[key])
        self.assertEqual(len(a['children']),6)
        self.assertEqual(int(a['use'].sum()),42)
