"""End-to-end checks on selected candidate populations and independent cameras."""
from pathlib import Path
import csv
import unittest

from experiments.v3i_wins import wins


ROOT=Path(__file__).resolve().parents[1]/'results/v3i'


def load(name):
    with (ROOT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class RolloutTests(unittest.TestCase):
    def test_extra_revised_controls_hold_depth_fixed_while_adding_colour(self):
        rows=load('revised_controls')
        self.assertEqual(len(rows),49)
        indexed={(r['section'],r['arm']):r for r in rows}
        for tag in ['single','fused']:
            for section in {r['section'] for r in rows}:
                a=indexed[section,tag+'_tier']
                b=indexed[section,tag+'_rgb']
                for name in ('views','valid','hits','mae_cm','ok10_pct','edge10_pct','miss_pct'):
                    self.assertEqual(a[name],b[name])
        for arm in ('rich8','go_shared','evidence_rgb'):
            self.assertEqual(indexed['all',arm],next(r for r in load('revised_maps')
                if r['arm']==arm and r['section']=='all'))

    def test_final_table_preserves_common_support_and_source_metrics(self):
        table=load('summary')
        self.assertEqual(len(table),8)
        self.assertEqual({(r['pairs'],r['common'],r['views'],r['valid']) for r in table},
                         {('411','15806','1275','192565612')})
        for i,(track,label) in enumerate([('fixed','neural'),('revised','revised')]):
            group=table[4*i:4*i+4]
            self.assertEqual([r['track'] for r in group],[track]*4)
            self.assertEqual([r['arm'] for r in group],['rich8','evidence_rgb','small_rgb','go_shared'])
            original={r['arm']:r for r in load(label+'_maps') if r['section']=='all'}
            original.update({r['arm']:r for r in load('compact') if r['track']==track})
            for r in group:
                mark=original[r['arm']]
                for key in ('mae_cm','ok10_pct','miss_pct','psnr','ssim','lpips'):
                    self.assertEqual(r[key],mark[key])
                self.assertEqual(int(r['total_points']),int(mark['gaussians'])+int(r['extra_rgb']))
            for r in load(label+'_paired'):
                delta=float(original[r['arm']]['ok10_pct'])-float(original[r['reference']]['ok10_pct'])
                self.assertAlmostEqual(delta,100*(int(r['fixed'])-int(r['broken']))/192565612)
        rows=load('wins')
        self.assertEqual(len(rows),12)
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in ('both','only_rgb','only_depth','neither','unpaired_hit')),1275)
            self.assertEqual(int(r['unpaired_hit']),5)
            self.assertLessEqual(int(r['all_quality']),int(r['both']))

    def test_neural_maps_have_unchanged_pixel_denominator(self):
        rows=load('neural_maps')
        self.assertEqual(len(rows),63)
        all_rows={r['arm']:r for r in rows if r['section']=='all'}
        self.assertEqual(len(all_rows),9)
        for row in all_rows.values():
            self.assertEqual((row['views'],row['valid']),('1275','192565612'))
        a,b=all_rows['evidence_tier'],all_rows['evidence_rgb']
        for k in ('gaussians','hits','mae_cm','ok10_pct','miss_pct','edge10_pct'):
            self.assertEqual(a[k],b[k])
        for r in load('neural_paired'):
            actual=float(all_rows[r['arm']]['ok10_pct'])-float(all_rows[r['reference']]['ok10_pct'])
            self.assertAlmostEqual(actual,100*(int(r['fixed'])-int(r['broken']))/192565612)

    def test_viewwise_no_paired_hit_is_not_a_win(self):
        base=dict(index='4',channels='30',valid='10',hit='9',abs_m='1.8',sse='250',
                  ok10='5',ssim='0.45',lpips='0.41')
        test=dict(base,abs_m='1.6',sse='220',ssim='0.50',lpips='0.38',ok10='6')
        r=wins([test,dict(test,hit='0')],[base,base])
        self.assertEqual((r['all_quality'],r['both'],r['unpaired_hit']),(1,1,1))
        with self.assertRaises(ValueError):
            wins([test],[dict(base,index='12')])

    def test_trajectories_keep_same_training_inputs(self):
        for name in ('edits','revised_edits'):
            parts=load(name)
            for r in parts:
                self.assertEqual((r['groups'],r['writes'],r['sites']),('1276','3827','260304'))
        prior={r['version']:r['model_sha'] for r in load('edits')}
        for r in load('revised_edits'):
            self.assertEqual(prior[r['version']],r['model_sha'])
