"""Sparse shape coding must preserve every unrelated byte in the original map."""
import unittest
import numpy as np
from splatgain.v5_wire import encode,decode
from splatgain.v8_prefetch import patch_shape
from splatgain.v8_support import rewrite


class PrefetchTests(unittest.TestCase):
    def test_same_codes(self):
        gen=np.random.default_rng(112)
        a=gen.uniform(.02,.85,size=(4000,14)).astype("f")
        a[:,3:7]=gen.normal(size=(len(a),4))
        a[:,3:7]/=np.linalg.norm(a[:,3:7],axis=1,keepdims=True)
        raw=encode(a)
        x=decode(raw)
        self.assertEqual(patch_shape(raw,x,x),raw)
        y=x.copy()
        y[::3,3:7]=x[1,3:7]
        y[1::3,3:7]=-x[1::3,3:7]
        y[:,7:9]*=.67
        y[:,10]=np.minimum(1.,y[:,10]*1.4)
        joined=len(raw).to_bytes(4,"little")+raw+raw
        expected,n=rewrite(joined,[y,y],directional=False)
        b=patch_shape(raw,x,y)
        self.assertEqual(n,0)
        self.assertEqual(expected,joined[:4]+b+b)
        self.assertTrue(np.array_equal(decode(b)[:,:3],x[:,:3]))
        self.assertTrue(np.array_equal(decode(b)[:,11:],x[:,11:]))

    def test_invalid_edit(self):
        g=np.ones((4,14),dtype="f")
        g[:,3:7]=.5
        raw=encode(g)
        f=decode(raw)
        y=f.copy()
        y[1,0]+=.001
        with self.assertRaises(ValueError):
            patch_shape(raw,f,y)
