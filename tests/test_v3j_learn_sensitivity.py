"""Check attribution under changed hit counts without dropping any query."""
import unittest

from experiments.v3j_learn_sensitivity import exposure


class TestExposure(unittest.TestCase):
    def test_uses_global_hit_denominator(self):
        def rows(a,b,c,d):
            key = [('raw',39,1,a),('raw',79,9,b),('bounded',39,3,c),('bounded',79,7,d)]
            return [dict(readout=m,index=i,hit=n,abs_m=v,scored='1') for m,i,n,v in key]
        direct = rows(.1,.9,.3,.7)
        changed = rows(.08,.9,.33,.7)
        result = exposure(direct,changed)
        self.assertEqual(result['queries'],2)
        self.assertEqual(result['index'],39)
        self.assertAlmostEqual(result['raw_mm'],2.)
        self.assertAlmostEqual(result['bounded_mm'],-3.)
        self.assertAlmostEqual(result['reversal_mm'],5.)
        self.assertAlmostEqual(result['top_share_pct'],100.)
        self.assertRaises(ValueError,exposure,direct,changed[:-1])
        self.assertRaises(ValueError,exposure,direct,changed+changed)


if __name__=='__main__':
    unittest.main()
