"""Tiny optical consistency cases in explicit sensor units, no GPU runtime required."""
import unittest
import numpy as np
from experiments.v7_native_support import capture,moves
from splatgain.v3x_compact import pack,unpack


class CheckSupport(unittest.TestCase):
    def test_projection(self):
        T=np.eye(4)[None,:3].repeat(4,axis=0)
        z=np.full((4,5,7),10000,dtype="u2")
        rgb=np.full((*z.shape,3),102,dtype="u1")
        z[0,1,3]=5000
        z[3,2,3]=0
        g=np.zeros((3,14),"f")
        g[:,2]=[1.,2.,3.]
        result,_=capture(4,np.array([4.,4.,3.,2.]),T,z,rgb,g)
        np.testing.assert_array_equal(result[0,:6],[0,2,1,0,1,1])
        np.testing.assert_array_equal(result[1,:6],[2,0,0,1,0,0])
        np.testing.assert_allclose(result[1,7:10]/result[1,6],.4)
        self.assertEqual(result[2,11],3.)

    def test_proposal(self):
        g=np.zeros((4,14),"f")
        g[:,2]=2.
        g[:,3]=1.
        g[:,7:10]=.01
        g[:,10:]=.4
        raw=pack(g)
        seed=g[:3].copy()
        seed[0,10]=.6
        seed[1,10]=.23
        signals=np.zeros((4,12),"f")
        signals[0,:6]=[0,3,3,0,2,2]
        signals[1,:6]=[2,0,0,2,0,0]
        signals[1,6:10]=[5,2,2,2]
        result,original=moves(raw,pack(seed),signals)
        self.assertEqual(result["full"],raw)
        self.assertTrue(np.all(unpack(result["empty"])[:,10]*255.==original))
        self.assertEqual(unpack(result["stable"])[3,10],0.)
        self.assertLess(unpack(result["trimmed"])[0,10],.4)
        self.assertTrue(np.array_equal(unpack(result["strict"])[:2,10],g[:2,10]))


if __name__=="__main__":
    unittest.main()
