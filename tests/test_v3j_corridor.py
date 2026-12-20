from pathlib import Path
import csv
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'results/v3j'


def records(name):
    with (ROOT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class Evidence(unittest.TestCase):
    def test_provenance_and_no_hidden_persisted_votes(self):
        folds=records('folds')
        for n,(f,l,s,i) in enumerate(zip(folds,records('ledger'),records('surfaces'),records('edits'),strict=True),1):
            self.assertEqual(int(f['fold']),n)
            self.assertEqual(f['inputs'],l['input_sha'])
            self.assertEqual(f['inputs'],s['inputs'])
            self.assertEqual(f['poses'],s['track'])
            self.assertEqual(l['points'],s['points'])
            self.assertEqual(l['groups'],i['calls'])
            self.assertEqual(s['multi'],s['reversible'])
            self.assertEqual(int(i['sites']),int(f['anchors'])*204)
            self.assertLessEqual(int(s['same']),int(s['before']))
            self.assertGreaterEqual(int(s['same']),int(s['multi']))
            t=[r for r in records('fit') if int(r['fold'])==n]
            self.assertEqual(len(t),4)
            self.assertEqual(len(set(r['order_hash'] for r in t)),1)
            self.assertEqual({r['points'] for r in t},{l['points']})
            self.assertEqual({r['poses'] for r in t},{f['poses']})
            self.assertEqual({r['steps'] for r in t},{l['groups']})
            self.assertEqual(len({r['params'] for r in t if r['route']!='constant'}),1)
            for r in records('review'):
                if int(r['fold'])==n:
                    self.assertEqual(r['points'],l['points'])
                    self.assertLessEqual(int(r['revoked']),int(s['reversible']))

    def test_localization_is_not_counted_as_a_map_source(self):
        for a,b in zip(records('odometry'),records('folds'),strict=True):
            self.assertEqual(int(a['frames']),int(a['measured'])+int(a['coast']))
            self.assertEqual(a['writes'],b['writes'])
            self.assertNotEqual(a['sha'],b['poses'])
            self.assertGreater(int(a['links']),0)
            self.assertGreaterEqual(int(a['queries']),int(a['localized']))
        self.assertEqual(sum(int(a['queries'])-int(a['localized']) for a in records('odometry')),29)

    def test_admission_is_model_independent(self):
        from experiments.v3j_budget import admission
        grid=np.arange(19200,dtype='i2')
        chosen=admission(grid)
        self.assertEqual(len(chosen),2400)
        self.assertTrue((np.diff(chosen)>0).all())
        np.testing.assert_array_equal(chosen,admission(grid.copy()))
        with self.assertRaises(ValueError):
            admission(np.zeros(50,dtype='i2'))

    def test_correctness_and_coverage_conserve_pixels(self):
        for label in ('guard','self','visibility'):
            table=records(label)
            for arm in set(r['arm'] for r in table):
                rows=sorted((r for r in table if r['arm']==arm),key=lambda r:int(r['fold']))
                self.assertEqual([int(r['views']) for r in rows],[1158,398,372,388])
                self.assertEqual([int(r['missing']) for r in rows],[5,0,3,2])
                self.assertEqual(int(rows[0]['valid']),182225898)
                for r in rows:
                    self.assertAlmostEqual(sum(float(r[k]) for k in ('miss_pct','close_pct','distant_pct','ok10_pct')),100.)
                self.assertAlmostEqual(sum(float(r['mae_cm'])*int(r['hits']) for r in rows[1:])/
                                       int(rows[0]['hits']),float(rows[0]['mae_cm']))
