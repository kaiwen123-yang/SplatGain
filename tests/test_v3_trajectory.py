import unittest
import numpy as np

from splatgain.geometry import so3_exp
from splatgain.v3.trajectory import evaluate


def poses(points):
    p = np.repeat(np.eye(4)[None], len(points), axis=0)
    p[:, :3, 3] = points
    return p


class TrajectoryTests(unittest.TestCase):
    def test_constant_world_change(self):
        p = poses([[0,0,0], [1,0,0], [0,2,0], [1,0,3]])
        p[1, :3, :3] = so3_exp([.2, .3, .4])
        g = np.eye(4)
        g[:3, :3] = so3_exp([.1, -.4, .9])
        g[:3, 3] = [2., -3., 4.]
        np.testing.assert_allclose(list(evaluate(g@p, p).values()), 0., atol=1.e-12)

    def test_no_scale_and_no_reflection(self):
        p = poses([[-1,0,0], [0,0,0], [1,0,0]])
        q = p.copy()
        q[:, :3, 3] *= 2.
        result = evaluate(q, p)
        self.assertAlmostEqual(result["ate_rmse_m"], np.sqrt(2./3.))
        self.assertAlmostEqual(result["rpe_translation_rmse_m"], 1.)
        points = np.vstack([np.eye(3), -np.eye(3)])
        mirrored = poses(points*[-1,1,1])
        self.assertAlmostEqual(evaluate(mirrored, poses(points))["ate_rmse_m"], 2./np.sqrt(3.))

    def test_consecutive_steps_use_body_coordinates(self):
        p = poses([[0,0,0], [1,0,0], [2,0,0]])
        q = p.copy()
        q[1, :3, :3] = so3_exp([0., 0., np.pi/2])
        q[2, :3, :3] = q[1, :3, :3]
        result = evaluate(q, p)
        self.assertAlmostEqual(result["ate_rmse_m"], 0.)
        self.assertAlmostEqual(result["rpe_translation_rmse_m"], 1.)
        self.assertAlmostEqual(result["rpe_rotation_rmse_rad"], np.pi/2/np.sqrt(2.))

    def test_pure_rotation_and_extreme_angles(self):
        p = poses(np.zeros((2,3)))
        for angle in (1.e-10, .75, np.pi):
            q = p.copy()
            q[1, :3, :3] = so3_exp([angle,0.,0.])
            result = evaluate(q,p)
            self.assertEqual(result["ate_rmse_m"], 0.)
            self.assertAlmostEqual(result["rpe_rotation_rmse_rad"], angle, places=13)

    def test_invalid_sequences(self):
        p = poses(np.zeros((3,3)))
        for q in (p[:2], p[0], p[:, :3], p.astype(complex)):
            with self.assertRaises(ValueError):
                evaluate(q, p)
        with self.assertRaises(ValueError):
            evaluate(p[:1], p[:1])
        for i, j, value in ((0,0,-1.), (0,0,1.1), (2,3,np.nan), (3,0,.5)):
            q = p.copy()
            q[1,i,j] = value
            with self.assertRaises(ValueError):
                evaluate(p,q)
