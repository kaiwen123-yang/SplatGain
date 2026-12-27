"""No geometry re-encoding during a factorial opacity intervention."""
import unittest
from itertools import product
import numpy as np
from splatgain.v3x_compact import pack,unpack
from splatgain.v3ba_commit import alter,alpha,splice,SWAPS


class Crossing(unittest.TestCase):
    def setUp(self):
        data=np.zeros((19,14),"f")
        data[:,3]=1.
        data[:,7:10]=.03
        data[:,10:]=.4
        data[:,:3]=np.arange(57).reshape(-1,3)/19.
        self.first=pack(data)
        data[8:,:3]+=.031
        self.second=pack(data)
        self.mask=alpha(self.first).copy()
        self.mask[2:6]=0
        self.mask[15:17]=0

    def test_cube(self):
        self.assertEqual(set(SWAPS),set(product(range(2),repeat=3)))
        self.assertEqual(len(set(SWAPS.values())),8)
        observed=set()
        for code in SWAPS:
            b=splice(self.first,self.second,self.mask,8,code)
            observed.add(b)
            g=unpack(b)
            reference=unpack(self.second if code[0] else self.first)
            self.assertTrue(np.array_equal(g[:,:10],reference[:,:10]))
            self.assertTrue(np.array_equal(g[:,11:],reference[:,11:]))
            self.assertEqual((g[:8,10]==0).sum(),code[1]*4)
            self.assertEqual((g[8:,10]==0).sum(),code[2]*2)
        self.assertEqual(len(observed),8)
        self.assertEqual(splice(self.first,self.second,self.mask,8,(0,0,0)),self.first)
        self.assertEqual(splice(self.first,self.second,self.mask,8,(1,1,1)),alter(self.second,self.mask))

    def test_invalid_masks(self):
        for bad in (np.zeros(19,"f"),np.ones(19,"u1"),np.zeros(8,"u1")):
            with self.assertRaises(ValueError):
                alter(self.first,bad)
        with self.assertRaises(ValueError):
            splice(self.first,alter(self.second,self.mask),self.mask,8,(1,1,1))
        with self.assertRaises(ValueError):
            alpha(self.first[:-1]+bytes([self.first[-1]^1]))

    def test_attribution(self):
        from experiments.v3ba_audit import CUBE,explain
        self.assertEqual(SWAPS,CUBE)
        table={c:3*c[0]-2*c[1]+9*c[0]*c[1]*c[2]+7 for c in CUBE}
        v=explain(table)
        np.testing.assert_allclose([v[k] for k in ("camera","retirement","admission","change")],
                                   [6.,1.,3.,10.])
        with self.assertRaises(ValueError):
            explain({})
