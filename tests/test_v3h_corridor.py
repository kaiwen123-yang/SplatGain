import tempfile
import unittest
import csv
from pathlib import Path
import numpy as np
from experiments.v3h_common import select
from experiments.v3h_inputs import writes


class SharedInput(unittest.TestCase):
    def test_five_readouts_and_cross_lap_support(self):
        root=Path(__file__).resolve().parents[1]/'results/v3h'
        with (root/'depth.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),15)
        for k in {r['rule'] for r in rows}:
            group={r['arm']:r for r in rows if r['rule']==k}
            self.assertEqual(set(group),{'original','rich8','go_shared'})
            self.assertTrue(all(r['valid']=='192565612' for r in group.values()))
        with (root/'cross.csv').open() as f:
            cross=list(csv.DictReader(f))
        all_rows=[r for r in cross if r['group']=='all']
        self.assertEqual(len(all_rows),5)
        for row in all_rows:
            self.assertEqual((row['pairs'],row['matches'],row['common']),('411','15829','15751'))
        for k in ('measured_m','measured_common_m'):
            self.assertEqual(all_rows[2][k],all_rows[3][k])

    def test_view_prior_and_empty_support(self):
        from experiments.v3h_source import source_weights
        from experiments.v3h_birth import report
        x=np.eye(4)
        y=np.repeat(x[None],3,axis=0)
        y[1,0,3]=2.
        y[2,:3,:3]=np.diag([-1,1,-1])
        w=source_weights(x,y)
        self.assertEqual(w[0],1.)
        self.assertTrue(1.>w[1]>w[2]>.02)
        change=np.eye(4)
        change[:3,:3]=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        change[:3,3]=[2.,3.,-1.]
        np.testing.assert_allclose(w,source_weights(change@x,change@y))
        row=report('test','test','test',12,[1,55,0,0.,0,0,0,0,1,55,0,2])
        self.assertEqual((row['mae_cm'],row['miss_pct']),('',100.))

    def test_full_heldout_and_same_ray_denominators(self):
        root=Path(__file__).resolve().parents[1]/'results/v3h'
        def read(path):
            with path.open() as f:
                return list(csv.DictReader(f))
        maps=read(root/'maps.csv')
        self.assertEqual(len(maps),35)
        groups={r['arm']:r for r in maps if r['section']=='all'}
        self.assertEqual(set(groups),{'live','original','rich8','go_auto','go_shared'})
        for row in groups.values():
            self.assertEqual((row['views'],row['valid']),('1275','192565612'))
            self.assertEqual(row['same_hit_pixels'],'190905492')
            self.assertAlmostEqual(sum(float(row[k+'_pct']) for k in
                                       ('miss','ok10','close','distant')),100.)
        for arm,label in [('live','sg'),('go_auto','go')]:
            for name,col,keys in [('appearance','renderer',['psnr','ssim','lpips']),
                                  ('geometry','rule',['mae_cm','ok10_pct','miss_pct','p95_cm'])]:
                ref,=[r for r in read(root.parent/'v3f'/(name+'.csv'))
                      if r[col]=='gs' and r['section']=='all' and r['arm']==label]
                for k in keys:
                    self.assertAlmostEqual(float(groups[arm][k]),float(ref[k]))
        for r in read(root/'repairs.csv'):
            self.assertAlmostEqual(100*(int(r['fixed'])-int(r['broken']))/int(r['valid']),float(r['net_pp']))
            same={q['arm']:float(q['ok10_pct']) for q in maps if q['section']==r['section']}
            self.assertAlmostEqual(same['rich8']-same['original'],float(r['net_pp']))

    def test_matching_birth_ablation(self):
        path=Path(__file__).resolve().parents[1]/'results/v3h/birth.csv'
        with path.open() as f:
            data=list(csv.DictReader(f))
        self.assertEqual(len(data),18)
        for j in range(0,len(data),3):
            x,y,z=data[j:j+3]
            self.assertEqual([r['mode'] for r in (x,y,z)],['all','birth_lap','random'])
            self.assertEqual(y['points'],z['points'])
            for k in ('arm','section','valid','views'):
                self.assertEqual(len({r[k] for r in (x,y,z)}),1)

    def setUp(self):
        self.manifest=[dict(id=i,t=i*33333333,map=int(i%8 in (0,3,6)))
                       for i in range(10204) if i%8!=4]

    def test_full_schedule(self):
        ids=writes(self.manifest)
        self.assertEqual(len(ids),3827)
        self.assertFalse(set(ids)&set(range(4,10204,8)))
        self.manifest[0]['map']=0
        with self.assertRaises(ValueError):
            writes(self.manifest)

    def test_exclude_queries_reordering_and_missing_writes(self):
        active=[r['id'] for r in self.manifest if not r['map']]
        ids=np.asarray([r['id'] for r in self.manifest if r['id'] not in active[:6]])
        poses=np.tile(np.eye(4),(len(ids),1,1))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'poses.npz'
            np.savez(path,ids=ids,poses=poses)
            self.assertEqual(len(select(self.manifest,path)),3827)
            for variant in (ids[::-1],np.r_[ids[:-1],10204]):
                np.savez(path,ids=variant,poses=poses)
                with self.assertRaises(ValueError):
                    select(self.manifest,path)
