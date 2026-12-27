import unittest
import numpy as np
from splatgain.v3at_credit import classify, transitions, split


class ClosedMapCredit(unittest.TestCase):
    def test_total_partition(self):
        a = classify(np.full(4,2.), np.array([2.045,1.8,2.2,0]))
        np.testing.assert_array_equal(a, np.arange(4))
        q = transitions(np.repeat(a,4),np.tile(a,4))
        self.assertTrue(all(v==1 for v in q.values()))
        self.assertEqual(sum(q.values()),16)
        with self.assertRaises(ValueError):
            classify(np.ones(2),np.array([np.nan,.6]))
        with self.assertRaises(ValueError):
            transitions(a,np.full_like(a,4))

    def test_two_interacting_edits(self):
        # Camera has one unit of isolated effect, only the paired old/new change has six.
        r = split({j:30+(j&1)+6*int(j&6==6) for j in range(8)})
        self.assertEqual([r[k] for k in ("camera","old","new","delta","old_new","triple")],[1,3,3,7,6,0])
        self.assertEqual((r["new_first"], r["new_last"]),(0,6))

    def test_order_reversal_and_missing_branches(self):
        rng = np.random.default_rng(4)
        for _ in range(1024):
            x = dict(enumerate(rng.integers(0,5000000,8)))
            r,t = split(x),split({i:x[7-i] for i in x})
            for name in ("old","new","camera","delta"):
                self.assertAlmostEqual(r[name],-t[name])
        del x[5]
        with self.assertRaises(ValueError):
            split(x)
