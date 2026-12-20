import tempfile
import unittest
import csv
from pathlib import Path
import numpy as np
from experiments.v3h_common import select
from experiments.v3h_inputs import writes


class SharedInput(unittest.TestCase):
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
