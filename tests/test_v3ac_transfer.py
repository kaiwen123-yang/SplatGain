import unittest
import numpy as np
from splatgain.v3x_compact import pack,unpack

try:
    from scipy.special import spence
    from splatgain.v3ac_transfer import units,exchange,adjust
except ImportError:
    spence = None


@unittest.skipUnless(spence is not None,"SciPy required")
class Transfer(unittest.TestCase):
    def test_exact_balance_with_ties_and_zero(self):
        rng = np.random.default_rng(312)
        for n in (0,1,13,800):
            a = rng.integers(0,65,n,dtype="i8")
            for k in (0,int(a.sum()//3),int(a.sum())):
                p = units(a,k)
                self.assertEqual(int(p.sum()),k)
                self.assertTrue(np.all((p>=0)&(p<=a)))
        self.assertEqual(units(np.ones(4,int),2).tolist(),[1,1,0,0])
        with self.assertRaises(ValueError):
            units(np.ones(3,int),4)

    def test_disjoint_spending_and_receiver_controls(self):
        a = np.arange(12)*10
        i = np.arange(len(a))
        src = i<=3
        stable = i>=2
        thin = (i==3)|(i==7)
        spend,incoming,other = exchange(a,src,i<=4,thin,stable)
        self.assertEqual(int(spend.sum()),15)
        self.assertEqual(int(incoming[7]),15)
        self.assertEqual(int(other.sum()),15)
        self.assertEqual(int(spend[3]),0)
        self.assertFalse(np.any((incoming>0)&(other>0)))
        self.assertTrue(np.all((a-spend+incoming)<=255))

    def test_integral_and_unchanged_bytes(self):
        g = np.zeros((64,14),"f")
        g[:,3],g[:,7:10],g[:,10] = 1.,.07,.71
        g[:,0] = np.linspace(-1.,1.,len(g))
        take = np.arange(len(g))
        give = 0*take
        x = pack(g)
        y = unpack(adjust(x,take,give))
        z = unpack(adjust(x,take,give,shrink=True))
        def energy(q):
            return q[:,7].astype("d")**2*spence(1.-q[:,10].astype("d"))
        np.testing.assert_allclose(energy(y),energy(z),rtol=.002)
        self.assertTrue(np.array_equal(z[:,10],unpack(x)[:,10]))
        with self.assertRaises(ValueError):
            adjust(x,take,take)
