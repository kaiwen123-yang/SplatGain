import unittest
import numpy as np
from splatgain.v3z_edges import support,separated,evaluate,rates


class TestThin(unittest.TestCase):
    def test_no_wrap_no_invalid_invention(self):
        z = np.full((24,37),2.)
        z[:,0] = 1.
        self.assertFalse(separated(z,3)[0].any())
        z[:,15] = 1.
        z[:,12] = 0.
        self.assertFalse(separated(z,3)[0].any())
        with self.assertRaises(ValueError):
            separated(z,13)

    def test_identity_and_miss(self):
        z = np.full((40,40),2.)
        z[:,20] = 1.
        ctx = support(z)
        for f,b in ctx.values():
            self.assertEqual(int(f.sum()),40)
            self.assertEqual(int(b.sum()),80)
        full = rates(evaluate(z,z,ctx))
        self.assertEqual(full["r3_paired_f1_pct"],100.)
        guessed = np.zeros_like(z)
        miss = rates(evaluate(z,guessed,ctx))
        self.assertEqual((miss["r3_miss_pct"],miss["r7_paired_f1_pct"]),(100.,0.))

    def test_overthick_surface(self):
        z = np.full((40,40),2.)
        z[:,20] = 1.
        g = z.copy()
        g[:,17:24] = 1.
        v = rates(evaluate(z,g,support(z)))
        self.assertEqual(v["r3_ok10_pct"],100.)
        self.assertEqual(v["r3_side_false_pct"],100.)
        self.assertEqual(v["r3_paired_f1_pct"],0.)

    def test_no_support_undefined(self):
        z = np.ones((40,40))
        self.assertEqual(rates(evaluate(z,z,support(z)))["r3_ok2_pct"],"")
