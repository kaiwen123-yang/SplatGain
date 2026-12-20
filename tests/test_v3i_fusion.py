import unittest
import numpy as np
from splatgain.v3i_fusion import Ledger,SourceState,pose_cost,revise


class SourceTests(unittest.TestCase):
    def test_versioned_rollback_is_atomic_and_not_transferable(self):
        ledger=Ledger(np.arange(3),np.zeros((3,2),int),np.arange(36).reshape(3,2,6).astype('f'),
                      np.array([[1.,1.],[.2,.5],[.1,0.]],'f'))
        state=SourceState(ledger)
        first=state.withdraw(0,np.array([0,1]),generation=0)
        with self.assertRaises(ValueError):
            state.withdraw(1,np.array([0]),generation=0)
        with self.assertRaises(ValueError):
            state.withdraw(1,np.array([0,1]),generation=1)
        second=state.withdraw(1,np.array([0]),generation=1)
        with self.assertRaises(ValueError):
            state.restore(first)
        with self.assertRaises(ValueError):
            SourceState(ledger).restore(second)
        state.restore(second)
        state.restore(first)
        self.assertEqual(state.generation,4)
        for a,b in zip(state.read(),ledger.check()):
            np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):
            state.restore(first)

    def test_refold_and_individual_undo(self):
        values=np.arange(36,dtype='f').reshape(3,2,6)
        ledger=Ledger(np.array([7,13,17]),np.ones((3,2),int),values,
                      np.array([[1.,1.],[1.,0.],[.5,0.]],'f'))
        base,counts,total=ledger.check()
        back,n,w=ledger.rollback(7,[0,1])
        np.testing.assert_allclose(back[0],(values[1,0]+.5*values[2,0])/1.5)
        np.testing.assert_equal(n,[2,0])
        self.assertEqual(w[1],0.)
        np.testing.assert_array_equal(ledger.check()[0],base)
        with self.assertRaises(ValueError):
            ledger.rollback(11,[0])

    def test_revision_invalidates_frozen_ray_and_recovers_neighbor(self):
        z=np.full((10,10),1000,'<u2')
        rgb=np.zeros((10,10,3),'u1')
        K=np.array([[100.,0,5.],[0,100.,5.],[0,0,1.]])
        poses={i:np.eye(4) for i in [3,0]}
        changed={i:p.copy() for i,p in poses.items()}
        changed[0][0,3]=.03
        old,stale,new,flags,c=revise([3,0],[(rgb,z)]*2,poses,changed,K,np.array([[5,5]]))
        self.assertEqual(old.pixels[1,0],55)
        self.assertEqual(new.pixels[1,0],52)
        self.assertEqual(int(flags[1,0]),31)
        np.testing.assert_allclose(stale.check()[0][0,0],.015,atol=1e-6)
        np.testing.assert_allclose(new.check()[0][0,0],0.,atol=1e-6)
        self.assertEqual(new.check()[1][0],2)

    def test_conflicting_or_unobserved_does_not_move_anchor(self):
        z=np.full((10,10),1000,'<u2')
        rgb=np.zeros((10,10,3),'u1')
        K=np.array([[100.,0,5.],[0,100.,5.],[0,0,1.]])
        poses={i:np.eye(4) for i in [3,0,6]}
        _,_,m,_,c=revise([3,0,6],[(rgb,z),(rgb,z*2),(rgb,z*0)],poses,poses,K,np.array([[5,5]]))
        self.assertEqual(m.check()[1][0],1)
        self.assertEqual(c[0],1)
        self.assertTrue(np.all(m.weight[1:]==0))
        self.assertEqual(m.check()[0][0,2],1.)

    def test_viewpoint_selection_rigid_invariant(self):
        a=np.tile(np.eye(4),(5,1,1))
        a[:,0,3]=np.arange(5)
        Q=np.array([[0.,-1,0,3.],[1,0,0,2.],[0,0,1,-1.],[0,0,0,1.]])
        np.testing.assert_allclose(pose_cost(Q@a,Q@a[2]),pose_cost(a,a[2]))
