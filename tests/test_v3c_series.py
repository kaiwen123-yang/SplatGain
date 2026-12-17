import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.v3b_report import read,save
from experiments.v3c_duel import slots
from experiments.v3c_series import PLAN,layout
from experiments.v3c_score import ORDER,validate
from experiments.v3c_across import collect,differences,aggregate
from experiments.v3c_reel_source import select,masks
from experiments.v3c_board import bundle,sensitivity,html,compare_table
import numpy as np


class Series(unittest.TestCase):
    def test_published_rounds(self):
        rows=collect()
        differences_by_scene=differences(rows)
        self.assertTrue({'1_xyz','1_desk','1_desk2','1_room'}<=set(r['scene'] for r in differences_by_scene))
        standard=[r for r in differences_by_scene if r['category']=='standard']
        means=aggregate(differences_by_scene)
        self.assertTrue(all(r['scenes']==len(standard) for r in means))
        self.assertEqual(means,aggregate(standard))
        with self.assertRaises(ValueError):
            aggregate(standard+[standard[0]])

    def test_visual_support(self):
        self.assertEqual(select([None,1,2,None,3,4,5],3),[1,4,6])
        d=np.array([1.,1.,1.,1.,1.,0.])
        z=np.array([0.,1.,.7,1.3,.95,.95])
        np.testing.assert_array_equal(masks(d,z),[1,2,3,4,5,0])

    def test_report_exposure_and_filters(self):
        rows=collect()
        payload=bundle(rows)
        self.assertEqual(len(payload['scenes'])*2,len(rows))
        self.assertTrue(all(len(item['rounds'])==8 for item in payload['scenes'].values()))
        count=sum(p['sg']['category']=='standard' for p in payload['scenes'].values())
        sizes={r['group']:r['scenes'] for r in sensitivity(rows)}
        self.assertEqual(sizes['all'],count)
        self.assertEqual(sizes['no_room'],count-1)
        self.assertEqual(sizes['no_room_or_desk2'],count-2)
        self.assertEqual(sizes['new'],count-1)
        self.assertNotIn('__BUNDLE__',html(rows))
        with patch('experiments.v3c_board.put'):
            self.assertEqual(compare_table(rows).width,2272)

    def test_finished_program(self):
        from json import loads
        from experiments.v3c_across import ROOT,MAIN
        base=ROOT/'series'
        rows=collect()
        self.assertEqual({r['scene'] for r in rows if r['category']=='standard'},set(MAIN))
        self.assertEqual(len(rows),14)
        self.assertEqual(sum(r['scored'] for r in rows if r['method']=='go'),287)
        self.assertEqual(sum(r['writes'] for r in rows if r['method']=='sg'),1524)
        self.assertEqual(len(read(base/'recovery.csv')),2)
        for record in read(base/'recovery.csv'):
            self.assertEqual((record['sent'],record['go_integrated'],record['go_drops'],record['scored']),
                             ('78','77','616','0'))
        for r in read(base/'macro.csv'):
            expected=next(q for q in sensitivity(rows) if q['group']=='all' and q['metric']==r['metric'])
            self.assertAlmostEqual(float(r['sg']),expected['sg'])
            self.assertAlmostEqual(float(r['go']),expected['go'])
        text=(base/'compare.html').read_text(encoding='utf8')
        data=loads(text.split('const data=',1)[1].split(', ids=',1)[0])
        self.assertEqual(len(data['scenes']),7)
        self.assertEqual(len(data['metrics']),24)

    def test_native_panel_audit(self):
        base=Path(__file__).resolve().parents[1]/'results/v3c/series'
        for file in (base/'native').glob('*.csv'):
            scene=file.stem.rsplit('_',1)[0]
            native=read(file)
            self.assertEqual(len(native),PLAN[scene][2])
            self.assertEqual([int(r['packet']) for r in native],list(range(len(native))))
            if scene=='1_room':
                self.assertEqual([int(r['packet']) for r in native if r['native_max']=='0'],
                                 list(range(61,102)))
                self.assertTrue(all(int(r['observed_max'])>0 for r in native))

    def test_exposure(self):
        base=Path(__file__).resolve().parents[1]/'results/v3c/series'
        rows=read(base/'plan.csv')
        self.assertEqual({r['scene'] for r in rows},set(PLAN))
        for r in rows:
            data=tuple(int(r[k]) for k in ('pairs','poses','writes','references','scored','origin'))
            self.assertEqual(PLAN[r['scene']],data)
            self.assertEqual(int(r['scheduled'])-len(r['pose_gaps'].split()),data[2])
            self.assertEqual(int(r['queries'])-len(r['reference_gaps'].split()),data[4])
        main=[r for r in rows if 'recovery' not in r['scene']]
        self.assertEqual(sum(int(r['scored']) for r in main),287)
        self.assertEqual(sum(int(r['pairs']) for r in main),12333)

    def test_preserve_missing_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'track.csv'
            save(p,[dict(index=i,T_wc='' if i==8 else 'output') for i in range(17)])
            self.assertEqual(slots(p),[0,16])
        a,b=layout('1_desk2',Path('tum'),Path('track'))
        x,y=layout('1_desk2_recovery',Path('tum'),Path('track'))
        self.assertEqual(a,x)
        self.assertNotEqual(b,y)

    def test_fixed_step_exposure(self):
        for writes,seen in [(59,59),(72,72),(78,78),(99,83),(169,96),(452,96)]:
            rows=[dict(trial=i,method=method,inputs='a',track='b',cores=8,device='gpu',samples=150,
                       clients=1,mode='bench',steps=32,integrated=writes,seen=seen,binary='p',
                       gpu_mib=55.) for i,method in enumerate(ORDER)]
            validate(rows,writes)
            rows[0]['seen']-=1
            with self.assertRaises(ValueError):
                validate(rows,writes)
            rows[0]['seen']+=1
            rows[1]['integrated']-=1
            with self.assertRaises(ValueError):
                validate(rows,writes)
