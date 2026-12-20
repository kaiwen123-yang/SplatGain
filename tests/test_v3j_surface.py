import unittest
import numpy as np
from splatgain.v3i_fusion import Ledger
from splatgain.v3j_surface import classify,normals,propose,SAME,OCCLUDER,BEHIND,EDGE,UNKNOWN


class SurfaceTests(unittest.TestCase):
    def test_discontinuity_invalidates_normal(self):
        depth=np.full((17,17),1200,'u2')
        depth[:,11:]=2200
        K=np.array([[400.,0,8],[0,400.,8],[0,0,1.]])
        normal,valid=normals(depth,np.array([8*17+5,8*17+10,-1]),K)
        self.assertEqual(valid.tolist(),[True,False,False])
        np.testing.assert_allclose(normal[0],[0,0,1])

    def test_separate_surfaces_and_visibility(self):
        base=np.tile([0.,0.,2.,.3,.5,.7],(6,1))
        normal=np.tile([0.,0.,1.],(6,1))
        other=normal.copy()
        other[3]=[1.,0,0]
        move=np.array([0.,-.5,.5,0.,.03,0.])
        candidate=base.copy()
        candidate[:,2]+=move
        label,w=classify(base,candidate,np.arange(6)<5,normal,other,np.eye(3),move,np.ones(6))
        self.assertEqual(label.tolist(),[SAME,OCCLUDER,BEHIND,EDGE,EDGE,UNKNOWN])
        self.assertEqual((w>0).tolist(),[True,False,False,False,False,False])

    def test_one_real_vote_only(self):
        w=np.array([[1,1],[.6,0],[.7,0]],'f')
        val=np.arange(36).reshape(3,2,6).astype('f')/100
        s=Ledger(np.array([3,6,11]),np.ones_like(w,dtype='i4'),val,w.copy())
        c=propose(s,(w>0).astype('u1'),np.zeros((2,3)))
        self.assertEqual(c.source[1],-1)
        self.assertIn(int(c.source[0]),[1,2])
        np.testing.assert_allclose(c.alternative,s.rollback(s.ids[c.source[0]],np.array([0]))[0])
        np.testing.assert_array_equal(w,s.weight)
