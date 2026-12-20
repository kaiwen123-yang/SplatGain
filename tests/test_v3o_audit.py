"""Guard the supplemental controls separately from the training pipeline."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ,{'DATA':'.','COR':'.','PREV':'.'}):
            from experiments import v3o_influence,v3o_replay,v3o_factor
        cls.influence=v3o_influence
        cls.replay=v3o_replay
        cls.factor=v3o_factor

    def test_equal_scene_does_not_mean_equal_frame_weight(self):
        base,removed=self.influence.summarize([80,20,100],[[8,0,-2],[4,2,0]])
        self.assertAlmostEqual(base,3.)
        np.testing.assert_allclose(removed,[0.,500./180.,7.])

    def test_undefined_leave_one_out_is_rejected(self):
        for n,d in [([2],[[1]]),([2,0],[[1,0]]),([2,1],[[1,0,1]])]:
            with self.assertRaises(AssertionError):self.influence.summarize(n,d)

    def test_motion_hook_is_scoped_to_a_single_replay(self):
        original=self.replay.engine.move
        def marker():return 7
        with self.assertRaises(RuntimeError):
            with self.replay.motion(marker):
                self.assertIs(self.replay.engine.move,marker)
                raise RuntimeError('interrupted')
        self.assertIs(self.replay.engine.move,original)

    def test_partial_membership_and_inactive_rows(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)
            # One four-member group, 22 pairs, two non-members, one rejected pair.
            owner=np.array([[0]*4+np.repeat(np.arange(1,23),2).tolist()+[-1,-1,23,23]])
            kept=np.zeros((1,24),int)
            kept[0,-1]=-1
            w=np.ones_like(kept)
            w[0,0]=2
            np.savez(path/'edit.npz',weights=w,kept=kept,owner=owner)
            x=self.factor.membership(path,np.empty_like(owner))
            np.testing.assert_array_equal(x[0],[4]*4+[2]*44+[0]*4)
            kept[0,0]=-1
            np.savez(path/'edit.npz',weights=w,kept=kept,owner=owner)
            with self.assertRaises(AssertionError):self.factor.membership(path,np.empty_like(owner))


if __name__=='__main__':unittest.main()
