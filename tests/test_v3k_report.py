import unittest
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parents[1]/'results/v3k'


def read(name):
    with (ROOT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class DisplayTests(unittest.TestCase):
    def test_all_figure_cells_and_common_cameras(self):
        data=read('report')
        self.assertEqual(len(data),15)
        files={'old':['previous'],'correct':['corrected_models','pivot_go_maps'],
               'verify':['review_models','pivot_go_review']}
        paired=read('shared')
        self.assertEqual({r['views'] for r in paired},{'1127'})
        self.assertEqual(len({r['valid'] for r in paired}),1)
        for group,paths in files.items():
            source=[v for path in paths for v in read(path)]
            methods=[r for r in data if r['protocol']==group]
            self.assertEqual({r['arm'] for r in methods},{'split','joint','go','mlp','direct'})
            for r in methods:
                rows=sorted([v for v in source if v['arm']==r['arm']],key=lambda q:int(q['fold']))
                self.assertEqual(len(rows),4)
                self.assertEqual(int(r['views']),1158)
                self.assertEqual(int(r['valid']),182225898)
                self.assertEqual(int(r['missing']),29 if group=='old' else 6)
                self.assertAlmostEqual(float(rows[0]['geometry'])+float(rows[0]['colour']),float(r['points']))
                for field in ('ok10_pct','mae_cm','miss_pct','edge10_pct','psnr','ssim','lpips'):
                    self.assertEqual(r[field],rows[0][field])
                for i in (1,2,3):
                    self.assertEqual(r[f'lap{i}'],rows[i]['mae_cm'])
            for p in read(group+'_pairs'):
                a,b=[next(v for v in source if v['fold']==p['fold'] and v['arm']==p[k]) for k in ('arm','reference')]
                self.assertEqual(a['valid'],b['valid'])
                self.assertAlmostEqual(float(a['ok10_pct'])-float(b['ok10_pct']),
                    100.*(int(p['corrected'])-int(p['broken']))/int(a['valid']))

    def test_pivot_maps_and_external_program(self):
        for n,r in enumerate(read('pivot_go'),1):
            a,=[q for q in read('pivot_localization') if int(q['fold'])==n]
            self.assertEqual(a['source'],r['poses'])
            initial,=[q for q in read('initial_go') if int(q['fold'])==n]
            for key in ('app','config','optimization','writes','inputs'):
                self.assertEqual(r[key],initial[key])
            self.assertNotEqual(r['sha'],initial['sha'])
            matches=[v for v in read('pivot_edits') if int(v['fold'])==n]
            self.assertEqual(len(matches),6)
            self.assertEqual({v['poses'] for v in matches},{r['poses']})
            self.assertEqual(len({v['sites'] for v in matches}),1)
            for v in matches:
                self.assertEqual(int(v['edited']),64*int(v['groups']))
                self.assertEqual(sum(int(v[t]) for t in ('restore','refit','narrow','broaden')),int(v['edited']))
