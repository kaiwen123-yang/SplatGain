"""Verify every intersection-only action claim and comparison from public rows."""
from pathlib import Path
from statistics import mean
import unittest

from experiments.v3h_stream_report import read


ROOT = Path(__file__).resolve().parents[1]/'results/v3j/learn'


class TestSharedReceipts(unittest.TestCase):
    def test_shared_support(self):
        baseline = {(r['scene'],r['arm'],int(r['seed']),r['readout']):r
                    for r in read(ROOT/'stream_detail.csv')}
        rows = read(ROOT/'shared_detail.csv')
        self.assertEqual(len(rows),24)
        self.assertEqual(len({(r['scene'],r['seed'],r['readout']) for r in rows}),24)
        self.assertEqual(sum(int(r['queries']) for r in rows),486)
        for r in rows:
            direct = baseline[r['scene'],'direct',0,r['readout']]
            self.assertTrue(0<=int(r['changed'])<=int(r['overlap'])<=int(r['actions']))
            for k in ('queries','valid','track_sha','actions'):
                self.assertEqual(r[k],direct[k])
        pairs = read(ROOT/'shared_pairs.csv')
        self.assertEqual(len(pairs),12)
        for r in pairs:
            arm = r['reference']
            group = [c for c in rows if c['readout']==r['readout']]
            def diff(c, field):
                seed = 0 if arm in ('direct','seed') else int(c['seed'])
                b = baseline[c['scene'],arm,seed,r['readout']]
                return float(c[field])-float(b[field])
            self.assertEqual(len(group),12)
            gains = []
            for k,factor,field,wins in [('mae_cm',-10.,'depth_gain_mm','depth_wins'),
                                        ('ok10_pct',1.,'ok10_gain_pp','ok10_wins'),
                                        ('psnr',1.,'rgb_gain_db','rgb_wins')]:
                deltas = [factor*diff(c,k) for c in group]
                self.assertAlmostEqual(float(r[field]),mean(deltas),places=9)
                self.assertEqual(int(r[wins]),sum(d>0 for d in deltas))
                gains.append(deltas)
            count = sum(all(v>0 for v in triple) for triple in zip(*gains,strict=True))
            self.assertEqual(int(r['joint_wins']),count)


if __name__=='__main__':
    unittest.main()
