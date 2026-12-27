import unittest
import numpy as np
try:
    from scipy.spatial.transform import Rotation
    from splatgain.v3ai_aperture import Aperture, probe, revise
except ImportError:
    Rotation = None


@unittest.skipIf(Rotation is None, "scipy unavailable")
class ApertureTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[100., 0., 10.], [0., 100., 10.], [0., 0., 1.]])
        self.pos = np.array([[0., 0., 2.]])
        self.q = np.array([[1., 0., 0., 0.]])
        self.s = np.array([[.05, .05, .01]])
        self.camera = np.eye(4)[None]

    def test_narrow_x_unchanged_y(self):
        z = np.full((21, 21), 3000, "u2")
        z[:, 9:12] = 2000
        result = probe(self.pos, self.q, self.s, self.camera, self.K, [z])
        _, new = revise(self.q, np.log(self.s), result, "direction")
        self.assertLess(new[0, 0], new[0, 1])
        self.assertEqual(new[0, 2], np.log(.01))
        self.assertEqual(result.center[0], 1.)

    def test_occlusion_invalid_and_absent_center(self):
        for i in [0, 1000, 3000]:
            z = np.full((21, 21), 3000 if i == 3000 else i, "u2")
            if i != 3000:
                z[10, 10] = 2000
            result = probe(self.pos, self.q, self.s, self.camera, self.K, [z])
            self.assertEqual(float(result.pressure.sum()), 0.)
            _, new = revise(self.q, np.log(self.s), result, "direction")
            np.testing.assert_array_equal(new, np.log(self.s))

    def test_same_area_and_axis_exchange(self):
        rng = np.random.default_rng(315)
        p = rng.random((1024, 8))
        q = Rotation.random(len(p), random_state=rng).as_quat()[:, [3, 0, 1, 2]]
        s = np.broadcast_to(np.log(self.s), (len(p), 3)).copy()
        r = Aperture(p, None, None, None)
        patterns = []
        for key in ("direction", "orthogonal", "isotropic"):
            new_q, new = revise(q, s, r, key)
            self.assertTrue(((new <= s) & (new >= s-1.5)).all())
            np.testing.assert_allclose(new.sum(1), s.sum(1)-3.*p.mean(1))
            rot = Rotation.from_quat(new_q[:, [1, 2, 3, 0]]).as_matrix()
            original = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
            np.testing.assert_allclose(original[:, :, 2], rot[:, :, 2], atol=1.e-12)
            patterns.append(new[:, :2])
        np.testing.assert_allclose(patterns[0], patterns[1][:, ::-1])

    def test_wrong_grid_or_value(self):
        with self.assertRaises(ValueError):
            probe(self.pos, self.q, self.s, self.camera, self.K, [np.ones((21, 21))])
        with self.assertRaises(ValueError):
            revise(self.q, np.log(self.s), Aperture(np.ones((1, 8))*2, None, None, None), "direction")
