import unittest
import torch
from splatgain.v8_write_pose import pose_step, perturb, relative, limited, collect


class PoseStep(unittest.TestCase):
    def test_known_increment(self):
        t = torch.eye(4,dtype=torch.float64).repeat(19,1,1)
        delta = torch.zeros((19,6),dtype=t.dtype)
        delta[:,0]=.5
        moved = pose_step(t,delta)
        torch.testing.assert_close(moved[:,0,3],torch.full((19,),-.02,dtype=t.dtype))
        q=perturb(t)
        mm,rad=relative(t,q)
        self.assertAlmostEqual(mm,20.,places=7)
        self.assertAlmostEqual(rad,10.,places=7)
        torch.testing.assert_close(q[:,:3,:3].transpose(1,2)@q[:,:3,:3], t[:,:3,:3])

    def test_index_and_missing_camera(self):
        ids=torch.tensor([[1,1],[2,2],[2,2]])
        q=torch.randn(3,6)
        q[2]=q[1]
        step,seen=collect(q,ids,4)
        self.assertEqual(seen,2)
        self.assertTrue(torch.equal(step[1:3],limited(q[:2])))
        self.assertFalse(step[[0,3]].any())
