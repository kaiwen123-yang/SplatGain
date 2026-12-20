"""Numerical checks on both figure protocols, using public data only."""
from pathlib import Path
import csv
import unittest
from experiments.v3j_summary import combine,summary

BASE=Path(__file__).resolve().parents[1]/'results/v3j'


def read(name):
    with (BASE/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


class ThreeFoldReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=combine([BASE/(s+'.csv') for s in ('main','self','guard','visibility','budget')])
        cls.b=combine([BASE/(s+'.csv') for s in ('strict_main','strict_self')])

    def test_public_figure_is_exactly_reproducible(self):
        data=summary(self.a,self.b)
        self.assertEqual(len(data),18)
        self.assertEqual(read('report'),[{k:str(v) for k,v in r.items()} for r in data])
        for i in (1,2,3):
            a,b=self.a['small_joint',i],self.a['small_direct',i]
            self.assertEqual((a['geometry'],a['colour']),(b['geometry'],b['colour']))
            self.assertLessEqual(int(a['geometry'])+int(a['colour']),1250000)
            self.assertGreater(int(self.a['go',i]['geometry']),1250000)

    def test_paired_pixel_changes_conserve_both_masks(self):
        for base,table,expected in [(self.a,'paired',36),(self.b,'strict_paired',27)]:
            paired=read(table)
            self.assertEqual(len(paired),expected)
            for row in paired:
                i=int(row['fold'])
                a,b=base[row['arm'],i],base[row['reference'],i]
                self.assertEqual(a['valid'],b['valid'])
                self.assertEqual(a['valid'],row['valid'])
                self.assertAlmostEqual(float(a['ok10_pct'])-float(b['ok10_pct']),float(row['net_pp']))
                self.assertEqual(int(row['views']),sum(int(row[k]) for k in
                    ('both','only_rgb','only_depth','neither','unpaired_hit')))
                self.assertGreaterEqual(int(row['unpaired_hit']),int(a['missing']))

    def test_external_trajectories_use_the_correct_fold(self):
        for strict,model in zip(read('odometry'),read('strict_go'),strict=True):
            n=int(strict['fold'])
            a,=read(f'go_{n}')
            self.assertEqual(a['inputs'],model['inputs'])
            self.assertNotEqual(a['poses'],model['poses'])
            self.assertEqual(a['backend'],model['app'])
            self.assertEqual(strict['sha'],model['poses'])
            self.assertEqual(self.b['go',n]['geometry'],model['points'])
            self.assertEqual(self.a['go',n]['geometry'],a['points'])
