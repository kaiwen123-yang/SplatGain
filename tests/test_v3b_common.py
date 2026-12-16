from pathlib import Path
import tempfile
import unittest

from experiments.v3b_summary import common,summarize

BASE=Path(__file__).resolve().parents[1]/'results/v3b/system'


class CommonHits(unittest.TestCase):
    def test_published_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            summarize(BASE,out)
            for key in ['common','macro']:
                self.assertEqual((out/(key+'.csv')).read_text(),(BASE/(key+'.csv')).read_text())

    def test_inconsistent_net_and_missing_view(self):
        row=dict(scene='1_xyz',before='seed',after='geo',index='39',valid=8,common=5,
                 lost=1,added=2,fixed=2,broken=1,before_ok=2,after_ok=3,before_m=.8,after_m=.7)
        expected={('1_xyz',name,'39'):dict(valid=8,hit=n,ok2=m)
                  for name,n,m in [('seed',6,2),('geo',7,3)]}
        result,=common([row],expected)
        self.assertAlmostEqual(result['delta_cm'],-2.)
        self.assertEqual(result['delta_ok2_pp'],12.5)
        with self.assertRaises(ValueError):
            list(common([dict(row,broken=0)],expected))
        with self.assertRaises(ValueError):
            list(common([row,row],expected))
