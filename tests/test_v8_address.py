import unittest
import numpy as np
from splatgain.v5_wire import encode,decode
from splatgain.v8_address import split,control,fixed


def example():
    g=np.zeros((99,14),dtype="f")
    g[:,0]=np.linspace(.1,4.,len(g))
    g[:,2:4]=1.
    g[:,7:10]=.02
    g[:,10:]=.5
    return g


def packed(g):
    b=encode(g)
    return len(b).to_bytes(4,"little")+b+b


class AddressTests(unittest.TestCase):
    def test_constant_grid(self):
        x=packed(example())
        ids=[np.array([3,4]),np.array([7])]
        a,b,r=control(x,x,ids)
        self.assertEqual((a,b),(x,x))
        self.assertEqual(r[0]["drifted"],0)

    def test_changed_extent(self):
        g=example()
        x=packed(g)
        g[-1,0]=4.1
        g[-1,10]=.8
        y=packed(g)
        a,b,r=control(x,y,[[98],[98]])
        self.assertEqual(r[0]["clipped"],1)
        self.assertGreater(r[0]["drifted"],0)
        for j in (0,1):
            raw=decode(split(x)[j])
            locked=decode(split(a)[j])
            grid=decode(split(b)[j])
            self.assertTrue(np.array_equal(locked[:98],raw[:98]))
            self.assertAlmostEqual(float(locked[98,0]),4.)
            self.assertAlmostEqual(float(locked[98,10]),.8)
            self.assertTrue(np.array_equal(grid[:,3:],raw[:,3:]))
            self.assertLess(float(np.abs(grid-raw).max()),.0001)

    def test_routing_error(self):
        g=example()
        x=packed(g)
        g[4,10]=.2
        y=packed(g)
        with self.assertRaises(ArithmeticError):
            control(x,y,[[2],[2]])
        with self.assertRaises(ValueError):
            fixed(split(x)[0],split(x)[0],[101])
