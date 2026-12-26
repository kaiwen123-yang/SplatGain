import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from splatgain.v3v_graph import solve, _normal, skew, rigid, consensus


class GraphTest(unittest.TestCase):
    def test_normal_vs_dense(self):
        rng = np.random.default_rng(56)
        p,q = rng.normal(size=(2,90,3))
        w = rng.random(90)
        slots = np.repeat(np.arange(3),30)
        aa,bb,ab,a,b = _normal((p,q),p-q,w,slots,3)
        for i in range(3):
            active = slots==i
            def jac(x):
                return np.concatenate((np.broadcast_to(np.eye(3),(30,3,3)),-skew(x[active])),axis=-1)
            J = np.concatenate((jac(p), -jac(q)),axis=-1).reshape(-1,12)
            D = J.T * w[active].repeat(3)
            np.testing.assert_allclose(np.block([[aa[i],ab[i]],[ab[i].T,bb[i]]]),D@J,atol=2.e-12)
            np.testing.assert_allclose(np.r_[a[i],b[i]],D@(p[active]-q[active]).ravel(),atol=2.e-12)

    def test_rigid_and_loop(self):
        rng = np.random.default_rng(2001)
        p = rng.normal(size=(85,3))*.3 + [0.,0.,2.]
        R = Rotation.from_rotvec([.02,-.03,.01]).as_matrix()
        t = np.array([.08,0.,.1])
        q = p@R.T + t
        r, v = rigid(p, q, np.ones(len(p)))
        np.testing.assert_allclose(r, R, atol=1.e-10)
        np.testing.assert_allclose(v, t, atol=1.e-10)
        bad = q.copy()
        bad[:12] += 1.
        fit = consensus(p, bad, rng, near=False)
        self.assertEqual(int(fit.sum()), 73)
        path = np.repeat(np.eye(4)[None], 3, 0)
        result, info = solve(path, [(0,1,p,q,1.),(1,2,q,q,1.),(0,2,p,q,1.)])
        np.testing.assert_array_equal(result[0], path[0])
        self.assertLess(info["residual_rmse"], info["initial_rmse"]*.3)
        self.assertLess(np.linalg.norm(result[2, :3, 3]+R.T@t), .01)
        self.assertTrue(np.allclose(np.linalg.det(result[:,:3,:3]),1.))

    def test_unobservable(self):
        p = np.repeat([[0.,0.,1.]],15,0)
        self.assertIsNone(consensus(p, p, np.random.default_rng(3), near=False))
        path = np.repeat(np.eye(4)[None], 3, 0)
        path[1:,0,3] = [.8, 1.1]
        result, info = solve(path, [])
        np.testing.assert_allclose(result, path, atol=1.e-10)
