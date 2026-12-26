import unittest
import numpy as np
from splatgain.v3v_tube import attenuation, bounds, sweep
from splatgain.v3i_fusion import back, compatible


class TubeTest(unittest.TestCase):
    def test_attenuation_max(self):
        rng = np.random.default_rng(987)
        for m in range(1, 8):
            t = rng.uniform(0., 4., size=(4000, m))
            w = np.exp(-.5*t*t) * rng.random(t.shape)
            self.assertLessEqual(np.max((w*t).sum(1)/(1+w.sum(1))), attenuation(m))
            t0 = (attenuation(m)+np.sqrt(attenuation(m)**2+4))/2.
            w0 = m*np.exp(-t0*t0/2.)
            self.assertAlmostEqual(t0*w0/(1+w0), attenuation(m), places=9)
        self.assertEqual(attenuation(0), 0.)

    def test_actual_compatibility_and_random_transport(self):
        rng = np.random.default_rng(161)
        K = np.array([[462.,0.,324.],[0.,463.,239.],[0.,0.,1.]])
        n = 2000
        pixels = rng.uniform([0., 0.], [640., 480.], (n, 2))
        z = rng.uniform(.3, 8., n)
        anchor = np.c_[back(pixels, z, K), rng.uniform(0., 1., (n,3))].astype("f")
        for m in [0, 1, 2, 4, 6]:
            total = np.ones(n)
            truth = anchor[:, :3].astype(float).copy()
            for _ in range(m):
                v = pixels + rng.normal(0., 1.1, (n, 2))
                depth = z + rng.normal(0., .08, n)
                other = np.c_[back(v, depth, K), anchor[:,3:] + rng.normal(0., .08, (n,3))].astype("f")
                weight = compatible(anchor, other, K)
                total += weight
                truth += other[:, :3] * weight[:, None]
            truth /= total[:, None]
            base = anchor[:, :3].astype(float)
            stale = base + rng.normal(0., .06, base.shape)
            fixed, gain = sweep(base, stale, K, m)
            self.assertTrue(np.all(((truth-stale)**2).sum(1) >= ((truth-fixed)**2).sum(1) + gain - 1.e-10))
            self.assertTrue(np.allclose(sweep(base, truth, K, m)[0], truth, rtol=0., atol=1.e-10))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            bounds(np.zeros((3, 3)), np.eye(3), 1)
        with self.assertRaises(ValueError):
            attenuation(-1)
        with self.assertRaises(ValueError):
            sweep(np.ones((3,3)), np.full((3,3), np.nan), np.eye(3), 3)
