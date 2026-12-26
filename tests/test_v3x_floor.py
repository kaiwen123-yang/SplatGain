import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from splatgain.v3x_floor import basis,project,block_step


class FloorTest(unittest.TestCase):
    def test_tilt_and_plane(self):
        rng = np.random.default_rng(51)
        g = np.array([.02,1.,.1])
        g /= np.linalg.norm(g)
        T = np.repeat(np.eye(4)[None],21,axis=0)
        T[:,:3,:3] = Rotation.from_rotvec(np.linspace(0.,3.,len(T))[:,None]*g).as_matrix()
        T[1:,:3,3] = rng.normal(size=(20,3))
        p = rng.normal(size=(16000,3))
        p += (.65-p@g)[:,None]*g
        axes,r = basis(T,p,np.broadcast_to(g,p.shape),np.ones(len(p),bool))
        np.testing.assert_allclose(axes[:,2],g,atol=1.e-9)
        self.assertAlmostEqual(r["floor_m"],.65)
        out = project(T,axes)
        np.testing.assert_allclose(out[:,:3,3]@g,0.,atol=1.e-9)
        np.testing.assert_allclose(out[:,:3,:3],T[:,:3,:3],atol=1.e-9)
        np.testing.assert_allclose(project(out,axes),out,atol=1.e-9)

    def test_missing_floor(self):
        with self.assertRaises(ValueError):
            basis(np.repeat(np.eye(4)[None],20,0),np.zeros((10,3)),np.zeros((10,3)),np.zeros(10,bool))

    def test_three_dof(self):
        pair = np.array([[0,1],[1,2],[0,2]])
        v = np.array([[0,0,0],[1,2,.7],[4.,5.,1.]])
        step = block_step(pair,np.repeat(np.eye(3)[None],3,0),v[pair[:,0]]-v[pair[:,1]],3,0)
        np.testing.assert_allclose(step,v,atol=1.e-10)
