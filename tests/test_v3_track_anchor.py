import unittest

import numpy as np

from splatgain.odometry import motion, project, transform
from splatgain.real.sequence import Frame
from splatgain.v3_track_anchor import Anchored, covariance


def frame(i, T):
    K = np.array([[50., 0., 7.5], [0., 50., 7.5], [0., 0., 1.]])
    valid = np.ones((16, 16), dtype=np.float32)
    if i == 0:
        valid[:, :3] = 0.
    return Frame(str(i), float(i), K, T, np.ones((16, 16, 3), dtype=np.float32)*.4, valid)


class TestAnchors(unittest.TestCase):
    def test_rigid_invariance(self):
        T = motion([.1, -.02, .1], [.02, .1, .2])
        m = Anchored()
        f = frame(0, np.eye(4))
        m.integrate(0, f)
        center = m.model.field.center.numpy()
        cov = covariance(m.model.field)
        m.revise(0, T, "rigid")
        local = transform(m.model.field.center.numpy(), np.linalg.inv(T))
        after = covariance(m.model.field)
        np.testing.assert_allclose(project(local, f.K), project(center, f.K), atol=2.e-6)
        np.testing.assert_allclose(T[:3, :3] @ cov @ T[:3, :3].T, after, atol=1.e-10)
        np.testing.assert_allclose(m.metadata()["local"], center, atol=1.e-7)

    def test_fixed_and_replay(self):
        T = motion([0., 0., .001], [0., 0., 0.])
        maps = []
        for policy in ("rigid", "fixed", "replay"):
            m = Anchored(quota=16)
            m.integrate(0, frame(0, np.eye(4)))
            m.integrate(8, frame(8, np.eye(4)))
            original = m.ids.copy()
            result = m.revise(8, T, policy)
            self.assertEqual(result["mixed"], 16*13)
            self.assertEqual(result["owned"], 16)
            obs = m.metadata()
            self.assertEqual(len(obs["support_ids"]), m.model.counts.sum())
            self.assertEqual(len(np.unique(obs["uid"])), len(m.model.counts))
            self.assertEqual(len(set(original)-set(obs["uid"])), result["retired"])
            maps.append(m)
        rigid, fixed, replay = maps
        np.testing.assert_allclose(fixed.model.field.center, replay.model.field.center, atol=1.e-7)
        np.testing.assert_allclose(rigid.model.field.center[:-16, 2], 1.)
        np.testing.assert_allclose(fixed.model.field.center[:-16, 2], 1.0005)
        self.assertEqual(fixed.model.counts.max(), 2)
        with self.assertRaises(ValueError):
            fixed.revise(8, T, "fixed")
        with self.assertRaises(ValueError):
            fixed.revise(0, T, "rigid")
