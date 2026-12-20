"""Recompute public calibration, matched exposures and crossed branch identities."""
from math import isclose
from pathlib import Path
from statistics import mean
import unittest

from experiments.v3h_stream_report import read
from experiments.v3j_learn_cross import summarize


ROOT = Path(__file__).resolve().parents[1]/'results/v3j/learn'


class TestLearningReceipts(unittest.TestCase):
    def test_training_only_mixture(self):
        folder = ROOT/'exploratory'
        rows = read(folder/'calibration.csv')
        self.assertEqual(len(rows),45)
        self.assertEqual(len(set(r['params'] for r in rows)),1)
        chosen = {}
        for arm in ('distribution','dist_plain','dist_mlp'):
            group = [r for r in rows if r['arm']==arm]
            grid = (0.,.25,.5,.75,1.)
            self.assertEqual({(int(r['seed']),float(r['weight'])) for r in group},
                             {(s,w) for s in (11,29,47) for w in grid})
            w = max(grid,key=lambda t:mean(float(r['proxy_gain']) for r in group if float(r['weight'])==t))
            self.assertEqual([float(r['weight']) for r in group if r['selected']=='1'],[w]*3)
            chosen[arm] = w
        for out, count in ((ROOT,28),(folder,25)):
            decisions = read(out/'decisions.csv')
            self.assertEqual(len(decisions),count)
            for row in decisions:
                self.assertEqual((int(row['windows']),int(row['edits'])),(99,99*64))
                if out==folder and row['arm'] in chosen:
                    self.assertEqual(float(row['weight']),chosen[row['arm']])

    def test_crossed_utility_reproduction(self):
        data = read(ROOT/'cross_detail.csv')
        cells, group = summarize(data,ROOT)
        self.assertEqual(len(cells),36)
        self.assertEqual(len(group),6)
        for filename, rows in (('cross_cells.csv',cells),('cross_macro.csv',group)):
            for saved, actual in zip(read(ROOT/filename),rows,strict=True):
                for key, value in actual.items():
                    if isinstance(value,str):
                        self.assertEqual(saved[key],value)
                    else:
                        self.assertAlmostEqual(float(saved[key]),value,places=9)
        self.assertRaises(ValueError,summarize,data[:-1],ROOT)
        self.assertRaises(ValueError,summarize,data[1:]+data[-1:],ROOT)

    def test_persistent_coverage_and_comparisons(self):
        rows = read(ROOT/'stream_detail.csv')
        self.assertEqual(len(rows),304)
        lookup = {(r['arm'],r['readout'],r['scene'],int(r['seed'])):r for r in rows}
        self.assertEqual(len(lookup),len(rows))
        self.assertEqual(sum(int(r['queries']) for r in rows),6156)
        for (arm, mode, scene, seed),row in lookup.items():
            ref = lookup['direct',mode,scene,0]
            for key in ('track_sha','queries','valid'):
                self.assertEqual(row[key],ref[key])
            if arm not in ('v3i','seed'):
                self.assertEqual(int(row['actions']),int(ref['actions']))
                self.assertEqual(sum(int(row[k]) for k in ('narrow','broaden','refit','revoked')),
                                 int(row['actions']))
        for row in read(ROOT/'stream_macro.csv'):
            group = [r for r in rows if (r['readout'],r['arm'])==(row['readout'],row['arm'])]
            self.assertEqual(len(group),4*int(row['seeds']))
            for field in ('mae_cm','ok10_pct','psnr','miss_pct','penalty_cm','points'):
                self.assertAlmostEqual(float(row[field]),mean(float(r[field]) for r in group),places=8)
        for r in read(ROOT/'stream_pairs.csv'):
            diffs = []
            for (arm,mode,scene,seed),row in lookup.items():
                if arm==r['arm'] and mode==r['readout']:
                    other = lookup.get((r['reference'],mode,scene,seed)) or lookup[r['reference'],mode,scene,0]
                    diffs.append(10.*(float(other['mae_cm'])-float(row['mae_cm'])))
            self.assertEqual(len(diffs),12)
            self.assertTrue(isclose(mean(diffs),float(r['depth_gain_mm']),abs_tol=1.e-9))
            self.assertEqual(sum(v>0 for v in diffs),int(r['depth_wins']))
        for row in read(ROOT/'sensitivity.csv'):
            key = row['arm']
            scene, seed = row['scene'],int(row['seed'])
            for mode in ('raw','bounded'):
                gain = float(lookup['direct',mode,scene,0]['mae_cm'])-float(lookup[key,mode,scene,seed]['mae_cm'])
                self.assertAlmostEqual(10*gain,float(row[mode+'_mm']),places=8)


if __name__=='__main__':
    unittest.main()
