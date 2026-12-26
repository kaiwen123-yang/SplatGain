import unittest
import numpy as np
from splatgain.v3x_compact import pack,unpack,normals


class CompactTest(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(17).random((301,14),dtype=np.float32)
        g[:,:3] *= 6.
        g[:,2] = 1.
        g[:,3:7] = g[:,3:7]*2-1
        g[:,3:7] /= np.linalg.norm(g[:,3:7],axis=1,keepdims=True)
        g[:,8] = g[:,7]
        self.g = g

    def test_roundtrip(self):
        blob = pack(self.g)
        self.assertEqual(len(blob),72+16*len(self.g))
        c = unpack(blob)
        np.testing.assert_allclose(c[:,:3],self.g[:,:3],atol=5.e-5,rtol=0)
        np.testing.assert_allclose(c[:,10:],self.g[:,10:],atol=.5/255.+1.e-7,rtol=0)
        np.testing.assert_allclose(c[:,7:10],self.g[:,7:10],rtol=.0005)
        self.assertGreater(np.abs((normals(c)*normals(self.g)).sum(1)).min(),.9998)

    def test_tamper_or_truncation(self):
        raw = pack(self.g)
        for corrupt in [raw[:12],raw[:-1],bytes([raw[0]^1])+raw[1:], raw+b"0"]:
            with self.assertRaises(ValueError):
                unpack(corrupt)

    def test_shape(self):
        self.g[35,8] *= 1.01
        with self.assertRaises(ValueError):
            pack(self.g)
