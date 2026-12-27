import os
import unittest
import numpy as np

from splatgain.v3am_consensus import consensus_oracle, fit, color_bytes
from splatgain.v3x_compact import pack, unpack


class Radiance(unittest.TestCase):
    def test_tight_majorizer(self):
        rng = np.random.default_rng(305)
        for j in range(1024):
            n = 8
            w = rng.random((19,n))
            w = w/w.sum(1,keepdims=True)*rng.random((19,1))
            v = w*rng.random(w.shape)
            v[0] = 0.
            c = rng.random(n)
            target = rng.random(19)
            penalty = rng.uniform(0., .9 if j % 2 else 3., size=19)
            initial, g, H, D = consensus_oracle(w,v,penalty,c,target)
            self.assertGreaterEqual(np.linalg.eigvalsh(np.diag(D)-H)[0], -1.e-11)
            self.assertGreaterEqual(np.linalg.eigvalsh(H)[0], -1.e-11)
            after = np.clip(c-g/np.maximum(D,1.e-10),0.,1.)
            final = consensus_oracle(w,v,penalty,after,target)[0]
            self.assertLessEqual(final, initial+1.e-12)

    def test_independent_elimination(self):
        rng = np.random.default_rng(407)
        w = rng.uniform(0.,.09,(44,9))
        v = w*rng.random(w.shape)
        c = rng.random(9)
        p = 1.7*rng.random(len(w))
        y = rng.random(len(w))
        reference = (v@c)/v.sum(1)
        grad = w.T@(w@c+.05*(1.-w.sum(1))-y)
        grad += (p[:,None]*v*(c[None]-reference[:,None])).sum(0)
        np.testing.assert_allclose(grad, consensus_oracle(w,v,p,c,y)[1], atol=1.e-12)

    @unittest.skipUnless(os.getenv("SG_SURFACE_LIB"), "set SG_SURFACE_LIB")
    def test_cuda_two_contributors(self):
        k = np.array([[125.,0.,80.],[0.,125.,60.],[0.,0.,1.]])
        poses = np.eye(4)[None]
        rgba = np.full((1,120,160,3), 114, "u1")
        z = np.full((1,120,160), 10000, "u2")
        g = np.zeros((2,14),"f")
        g[:,2] = [2.,2.08]
        g[:,3] = 1.
        g[:,7:10] = [.0005,.0005,.0001]
        g[:,10] = [.70,.43]
        g[0,11:] = [.8,.5,.35]
        g[1,11:] = [.1,.3,.6]
        for mode in (0,1,2):
            w = np.array([[.70,(1.-.70)*.43]])
            v = w.copy()
            if mode:
                v[0,1] *= np.exp(-.5*(.08/(.035+.012*4))**2)
            for weight in (0.,.4,1.,2.):
                answer = fit(os.environ["SG_SURFACE_LIB"],g,poses,k,rgba,z,consensus=(1,mode,weight))
                np.testing.assert_array_equal(g[:,:11],answer[:,:11])
                for i in range(11,14):
                    c = g[:,i]
                    _, grad, _, D = consensus_oracle(w,v,np.array([weight]),c,np.array([114./255]))
                    expected = np.clip(c-grad/(D+.025),0.,1.)
                    np.testing.assert_allclose(expected, answer[:,i], atol=1.e-6)
                restored = unpack(color_bytes(pack(g),answer[:,11:]))
                np.testing.assert_array_equal(restored[:,:11], unpack(pack(g))[:,:11])
        with self.assertRaises(ValueError):
            fit(os.environ["SG_SURFACE_LIB"],g,poses,k,rgba,z,consensus=(.2,1,.1))
