"""Two-witness rule contract and counterfactual silence."""
import os
from unittest import TestCase
from unittest.mock import patch
import torch
import numpy as np


class Tests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with patch.dict(os.environ,{'VP':'.','DATA':'.','COR':'.','PREV':'.','V3O':'.'}):
            from experiments import v3q_veto as v
            cls.v=v

    def test_disagreement_blocks_all(self):
        plan=torch.full((102,),-1)
        plan[0]=5
        x=torch.zeros(102,326)
        f={'features':x}
        x[0,-20]=1.
        self.assertFalse(self.v.supported(f,plan))
        x[0,-8]=1.
        self.assertTrue(self.v.supported(f,plan))
        x[0,-7]=1.2
        self.assertFalse(self.v.supported(f,plan))

    def test_unselected_action_never_licenses_an_offer(self):
        x=torch.zeros(102,326)
        x[:,[-30,-18]]=12.
        a=torch.full((102,),-1)
        a[3]=1
        self.assertFalse(self.v.supported({'features':x},a))

    def test_full_noop_keeps_state_and_has_no_children(self):
        from types import SimpleNamespace
        from experiments.v3p_act import apply
        x=dict(ids=torch.arange(204))
        edit=dict(use=torch.zeros(204,dtype=torch.bool),revoke=torch.zeros(204,dtype=torch.bool),
                  children=torch.empty(0,19))
        model=SimpleNamespace(counts=np.ones(204))
        self.assertIs(apply(model,x,edit),model)
        idle=torch.full((102,),-1)
        self.assertTrue(torch.equal(self.v.retain(None,'veto',None,idle,None),idle))
