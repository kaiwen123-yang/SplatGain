"""Numerical checks of SO(3), product-flow targets and right camera twists."""
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.geometry import (
    flow_path, flow_step, project, projection_jacobian, so3_exp, so3_log,
)


class RotationTests(unittest.TestCase):
    def test_identity_small_and_quarter_turn(self):
        np.testing.assert_array_equal(so3_exp([0, 0, 0]), np.eye(3))
        np.testing.assert_array_equal(so3_log(np.eye(3)), np.zeros(3))
        w = np.array([-1e-14, 2e-14, -3e-14])
        assert_allclose(so3_log(so3_exp(w)), w, atol=1e-28, rtol=0)
        R = so3_exp([0, 0, np.pi / 2])
        assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-15)

    def test_principal_log_across_half_turn(self):
        for a in ([1, 0, 0], [0, -1, 0], [1, 1, -1], [1, 2, -4]):
            axis = np.array(a) / np.linalg.norm(a)
            for delta in (0, 1e-11, -1e-11, 0.01, -0.01):
                with self.subTest(axis=a, delta=delta):
                    R = so3_exp(axis * (np.pi + delta))
                    w = so3_log(R)
                    self.assertAlmostEqual(np.linalg.norm(w), np.pi - abs(delta), places=12)
                    assert_allclose(so3_exp(w), R, atol=4e-15, rtol=0)
                    if delta:
                        self.assertLess((w @ axis) * delta, 0)

    def test_random_rotation_roundtrip(self):
        rng = np.random.default_rng(302)
        for w in rng.normal(size=(64, 3)) * 3:
            R = so3_exp(w)
            assert_allclose(R.T @ R, np.eye(3), atol=2e-15, rtol=0)
            self.assertAlmostEqual(np.linalg.det(R), 1.0, places=13)
            assert_allclose(so3_exp(so3_log(R)), R, atol=5e-15, rtol=0)

    def test_bad_inputs(self):
        for bad in (np.eye(2), 2 * np.eye(3), np.diag([1, 1, -1]), np.full((3, 3), np.nan)):
            with self.assertRaises(ValueError):
                so3_log(bad)
        with self.assertRaises(ValueError):
            so3_exp([0, np.inf, 1])


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.args = (so3_exp([0.3, -0.4, 0.1]), np.array([1., 2., -1.]),
                     so3_exp([-1.2, 0.3, 0.9]), np.array([-1., 4., 5.]))

    def test_endpoints_and_increment(self):
        R0, p0, R1, p1 = self.args
        for t, expected in ((0, (R0, p0)), (1, (R1, p1))):
            R, p, w, v = flow_path(*self.args, t)
            assert_allclose(R, expected[0], atol=1e-14)
            assert_allclose(p, expected[1], atol=1e-14)
        R, p, w, v = flow_path(*self.args, 0.4)
        for _ in range(6):
            R, p = flow_step(R, p, w, v, 0.1)
        assert_allclose(R, R1, atol=2e-14)
        assert_allclose(p, p1, atol=2e-14)
        with self.assertRaises(ValueError):
            flow_path(*self.args, 1.01)

    def test_body_angular_world_linear_velocity(self):
        eps, t = 1e-5, 0.37
        R, _, w, v = flow_path(*self.args, t)
        Rp, pp, *_ = flow_path(*self.args, t + eps)
        Rm, pm, *_ = flow_path(*self.args, t - eps)
        body_rate = R.T @ ((Rp - Rm) / (2 * eps))
        assert_allclose(body_rate, np.cross(w, np.eye(3)).T, atol=3e-10, rtol=0)
        assert_allclose((pp - pm) / (2 * eps), v, atol=1e-10, rtol=0)


class ProjectionTests(unittest.TestCase):
    def test_center_and_sign_convention(self):
        K = [[500, 0, 320], [0, 400, 240], [0, 0, 1]]
        args = (K, np.eye(3), np.zeros(3), [0, 0, 2])
        assert_allclose(project(*args), [320, 240])
        assert_allclose(projection_jacobian(*args),
                        [[-250, 0, 0, 0, -500, 0], [0, -200, 0, 400, 0, 0]])

    def test_six_right_perturbations(self):
        K = np.array([[510, 1.5, 319], [0, 520, 254], [0, 0, 1]])
        R, p = so3_exp([0.8, 1.1, -0.5]), np.array([1., -2., 3.])
        points = np.array([[0.04, -0.10, 0.7], [-0.2, 0.5, 3.0], [0.6, 0.8, 5.2]])
        X = points @ R.T + p
        expected = points @ K.T
        assert_allclose(project(K, R, p, X), expected[:, :2] / expected[:, 2:])
        J = projection_jacobian(K, R, p, X)
        self.assertEqual(J.shape, (3, 2, 6))
        eps = 1e-6
        # A single basis vector is either pure translation or pure rotation.
        # This is the exact right group perturbation for each column.
        def displaced(d):
            return project(K, R @ so3_exp(d[3:]), p + R @ d[:3], X)
        numeric = np.stack([(displaced(d) - displaced(-d)) / (2 * eps)
                            for d in np.eye(6) * eps], axis=-1)
        assert_allclose(J, numeric, atol=3e-7, rtol=0)

    def test_invalid_camera_input(self):
        for point in ([0, 0, 0], [0, 0, -1], [1, 2], [1, 2, np.nan]):
            with self.assertRaises(ValueError):
                project(np.eye(3), np.eye(3), np.zeros(3), point)
        with self.assertRaises(ValueError):
            projection_jacobian(np.zeros((3, 3)), np.eye(3), np.zeros(3), [1, 2, 1])
