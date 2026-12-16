"""Checks for causal registration, geometric degeneracy and local RGB-D BA."""
import unittest

import cv2
import numpy as np

from splatgain.odometry import Observation, motion, project, transform
from splatgain.v3_track import (change, image_jacobian, observability, predict,
                                 register_window, sample)
from splatgain.v3_track_ba import bundle, linearise, solve_step


def sample_obs():
    rng = np.random.default_rng(351)
    K = np.array([[340., 0., 159.5], [0., 340., 119.5], [0., 0., 1.]])
    gray = cv2.GaussianBlur(rng.integers(0, 256, (240, 320), dtype=np.uint8), (5, 5), 1.)
    return Observation(0., K, gray, np.ones_like(gray, dtype=np.float32)*1.5)


class Track(unittest.TestCase):
    def test_prediction(self):
        T = motion([.1, 0., 0.], [0., .05, 0.])
        self.assertIsNone(predict([(0., np.eye(4))], 1.))
        self.assertIsNone(predict([(0., np.eye(4)), (1., T)], 10.))
        np.testing.assert_allclose(predict([(0., np.eye(4)), (1., T)], 2.), T@T, atol=1.e-12)

    def test_jacobian(self):
        K = sample_obs().K
        p = np.array([[.3, .4, 1.2], [-.1, -.2, 2.]])
        g = np.array([[2., 1.], [1., -.4]])
        J = image_jacobian(p, g, K)
        for i in range(6):
            d = np.eye(6)[i]*1.e-6
            def value(step):
                return np.sum(g*project(transform(p, motion(step[:3], step[3:])), K), axis=1)
            np.testing.assert_allclose(J[:, i], (value(d)-value(-d))/2.e-6, atol=1.e-6)

    def test_static_patch(self):
        obs = sample_obs()
        cloud = sample(obs, np.eye(4), 0)
        seed = motion([.002, .001, .003], [0., .002, 0.])
        result, report = register_window([cloud], obs, seed, None, cloud)
        self.assertEqual(report["status"], "accept")
        self.assertLess(change(np.eye(4), result)[0], .001)
        self.assertGreater(report["test_blocks"], 5)

    def test_low_texture(self):
        seed = motion([.1, 0., 0.], [0., 0., 0.])
        obs = sample_obs()
        obs.gray.fill(0)
        c = sample(obs, np.eye(4), 0)
        result, report = register_window([c], obs, seed, None, c)
        self.assertEqual(report["status"], "degenerate")
        np.testing.assert_array_equal(result, seed)
        obs.z.fill(0.)
        result, report = register_window([c], obs, seed, None, c)
        self.assertEqual(report["status"], "no_overlap")
        np.testing.assert_array_equal(result, seed)

    def test_confounded_translation(self):
        B = np.eye(3)
        info = observability(np.block([[B, B], [B, B]]))
        self.assertAlmostEqual(info["obs_t"], 0.)
        self.assertAlmostEqual(info["obs_r"], 0.)

    def test_bundle_schur(self):
        rng = np.random.default_rng(411)
        K = [sample_obs().K]*3
        p = rng.uniform(-.4, .4, (30, 3)) + np.array([0, 0, 2.])
        actual = [motion([.1*j, 0., 0.], [0., .01*j, 0.]) for j in range(3)]
        meas = []
        for pose in actual:
            target = transform(p, np.linalg.inv(pose))
            meas.append(np.c_[project(target, K[0]), target[:, 2]])
        initial = [actual[0]] + [pose@motion([.005, -.004, .002], [0., 0., .003])
                                 for pose in actual[1:]]
        pts = p+rng.normal(0., .002, p.shape)
        residual, rows = linearise(pts, initial, K, meas)
        dcam, dpoint = solve_step(residual, rows, .001)
        J = np.zeros((len(p)*9, len(p)*3+12))
        for j, obs in enumerate(rows):
            J[j*9:(j+1)*9, j*3:(j+1)*3] = obs[:, :3]
            J[j*9:(j+1)*9, -12:] = obs[:, 3:]
        W = 1./(1.+residual.ravel()**2)
        H = (J.T*W)@J
        dense = np.linalg.solve(H+np.diag(.001*np.maximum(1., H.diagonal())), -(J.T*W)@residual.ravel())
        np.testing.assert_allclose(np.r_[dpoint.ravel(), dcam.ravel()], dense, atol=1.e-11)
        fixed, start, end = bundle(pts, initial, K, meas)
        self.assertLess(end, start*.001)
        self.assertLess(change(actual[-1], fixed[-1])[0], .0001)
        np.testing.assert_array_equal(fixed[0], initial[0])
