import unittest
from pathlib import Path
import csv
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'results/v3k'


def get(name):
    with (ROOT/f'{name}.csv').open() as f:return list(csv.DictReader(f))


class LongTests(unittest.TestCase):
    def test_early_horizon_and_late_opportunities(self):
        rows=get('learn/long_detail')
        self.assertEqual(sum(int(r['n']) for r in rows),2772)
        for u in get('learn/long_macro'):
            q=[v for v in rows if v['arm']==u['arm'] and v['step']==u['step']]
            self.assertEqual(sum(int(v['n']) for v in q),int(u['windows']))
            self.assertEqual(int(u['windows']),21 if u['arm']=='direct' else 63)
            for key in ('mae_mm','ok10_pct','gain','psnr'):
                self.assertAlmostEqual(float(u[key]),np.mean([float(v[key]) for v in q]))

    def test_causal_swap_signs(self):
        rows=get('learn/swap_detail')
        for u in get('learn/swap_macro'):
            q=[v for v in rows if all(v[k]==u[k] for k in ('kind','method','step'))]
            self.assertEqual(len(q),90)
            self.assertEqual({r['edited'] for r in q},{'64'})
            self.assertEqual(sum(int(r['swapped']) for r in q),int(u['changed']))
            self.assertEqual(sum(float(r['gain'])>1.e-6 for r in q),int(u['positive']))
            self.assertEqual(sum(float(r['gain'])< -1.e-6 for r in q),int(u['negative']))

    def test_old_controls_reproduced(self):
        old={(r['arm'],r['fold']):r for r in get('../v3j/strict_main')}
        for r in get('previous'):
            if r['arm'] in ('joint','go'):
                self.assertEqual(r,old[r['arm'],r['fold']])

    def test_all_budgeted_admissions_agree(self):
        for n in ('1','2','3'):
            r=[a for a in get('admission') if a['fold']==n]
            self.assertEqual(len(r),4)
            self.assertEqual(len({(a['ids'],a['points'],a['extra_points']) for a in r}),1)
            self.assertLessEqual(int(r[0]['points'])+int(r[0]['extra_points']),1250000)
            for k in r:
                self.assertEqual(int(k['edits']),0 if k['version']=='limit_none' else 64*int(k['groups']))

    def test_exploratory_terminal(self):
        data=get('learn/neighbour_detail')
        self.assertEqual(len(data),48)
        for u in get('learn/neighbour_macro'):
            members=[r for r in data if r['readout']==u['readout'] and r['arm']==u['arm']]
            self.assertEqual(len(members),12)
            self.assertAlmostEqual(np.mean([float(r['mae_cm']) for r in members]),float(u['mae_cm']))
