import unittest
import csv
from pathlib import Path
from statistics import mean
import numpy as np
from experiments.v3h_stream_report import aggregate, METRICS, LABELS


class Accounting(unittest.TestCase):
    def test_feedback_actually_reaches_frontend(self):
        path=Path(__file__).resolve().parents[1]/'results/v3h/feedback.csv'
        with path.open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),28)
        self.assertEqual(len({r['output_sha'] for r in rows}),7)
        self.assertEqual(len({(r['arm'],r['clock'],r['projection']) for r in rows}),28)
        for r in rows:
            self.assertEqual((r['poses'],r['writes'],r['queries']),('559','72','14'))
            if r['arm']=='seed':
                self.assertEqual(int(r['accepted_edited']),0)
            else:
                self.assertGreater(int(r['accepted_edited']),0)
                self.assertLessEqual(int(r['accepted_edited']),int(r['attached_edited']))

    def test_full_scene_and_numerical_control_pairing(self):
        root=Path(__file__).resolve().parents[1]/'results/v3h'
        def read(k):
            with (root/(k+'.csv')).open() as f:
                return list(csv.DictReader(f))
        detail=read('stream_detail')
        solvers=read('solvers')
        self.assertEqual((len(detail),len(solvers)),(152,24))
        self.assertEqual(sum(int(r['queries']) for r in detail+solvers),3564)
        for scene in ('1_desk','1_desk2','1_room','1_xyz'):
            for mode in ('bounded','raw'):
                group=[r for r in detail+solvers if r['scene']==scene and r['readout']==mode]
                self.assertEqual(len(group),22)
                self.assertEqual({(r['method'],int(r.get('seed',0))) for r in group},
                                 set(LABELS)|{(k,0) for k in ('analytic','adam','lm')})
                for k in ('track_sha','valid','planned','writes','queries'):
                    self.assertEqual(len({r[k] for r in group}),1)
                if scene=='1_desk2':
                    self.assertEqual((group[0]['planned'],group[0]['writes']),('78','59'))
        for row in read('stream_macro'):
            group=[r for r in detail if r['method']==row['method'] and r['readout']==row['readout']]
            for k in METRICS:
                self.assertAlmostEqual(float(row[k]),mean(float(r[k]) for r in group))

    @staticmethod
    def row():
        return dict(index='39',readout='bounded',all_rays=10,edge_rays=3,channels=120,
                    scored='1',hit=8,all_miss=2,all_ok2=3,all_ok10=4,repairs2=0,harms2=0,
                    common=7,abs_m=.16,common_abs_m=.12,ref_common_abs_m=.12,edge_ok2=1,
                    all_near=3,far=1,sse=1.2)

    def test_missing_rays_and_common_gain(self):
        base=self.row()
        row=dict(base,all_ok2=4,repairs2=2,harms2=1,common_abs_m=.113)
        data=aggregate([row],[base])
        self.assertAlmostEqual(data['common_gain_mm'],1.)
        self.assertAlmostEqual(data['mae_cm'],2.)
        self.assertAlmostEqual(data['penalty_cm'],21.6)
        self.assertEqual(data['ok2_pct'],40.)
        self.assertEqual(data['miss_pct'],20.)
        self.assertAlmostEqual(data['psnr'],20.)

    def test_no_unpaired_or_disappearing_failure(self):
        base=self.row()
        for r in (dict(base,hit=9),dict(base,index=40),dict(base,all_ok2=4),
                  dict(base,scored='0'),dict(base,readout='raw')):
            with self.assertRaises(ValueError):
                aggregate([r],[base])


class UIDTests(unittest.TestCase):
    def test_matched_corridor_receipts(self):
        root=Path(__file__).resolve().parents[1]/'results/v3h'
        with (root/'transfer.csv').open() as f:
            rows=list(csv.DictReader(f))
        with (root/'maps.csv').open() as f:
            base,=[r for r in csv.DictReader(f) if r['arm']=='rich8' and r['section']=='all']
        self.assertEqual(len(rows),7)
        self.assertEqual({(r['method'],int(r['seed'])) for r in rows[1:]},
                         {(a,s) for a in ('diag','joint') for s in (11,29,47)})
        for key in ('mae_cm','ok10_pct','psnr','ssim','lpips'):
            self.assertAlmostEqual(float(base[key]),float(rows[0][key]))
        for r in rows[1:]:
            self.assertEqual((r['calls'],r['skipped'],r['stale'],r['trailing']),('1275','0','0','0'))
            self.assertEqual(int(r['same_hits']),191567600)
            self.assertGreater(int(r['edited']),0)
            self.assertAlmostEqual(100*(int(r['fixed'])-int(r['broken']))/192565612,
                                   float(r['ok10_pct'])-float(rows[0]['ok10_pct']))

    def test_sparse_ids_and_split(self):
        from experiments.v3h_transfer import remap
        ids=np.array([0,2,5,11])
        dst,retired,added=remap(ids,[0,2,3,3,0],15,20)
        np.testing.assert_array_equal(dst,[0,5,11,15,16])
        np.testing.assert_array_equal(retired,[2])
        self.assertEqual(added,2)

    def test_fail_on_invalid_record(self):
        from experiments.v3h_transfer import remap
        for g in ([2,0],[0,0,0],[1,4],[2,2,0]):
            with self.assertRaises(ValueError):
                remap(np.arange(3),g,3,8)
        with self.assertRaises(ValueError):
            remap(np.arange(3),[0,1,2,1],3,3)
