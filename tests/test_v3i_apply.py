from pathlib import Path
import csv
import unittest

import numpy as np

from experiments.v3i_radiance import background
from splatgain.v3i_fusion import world


class PostRevision(unittest.TestCase):
    def test_appearance_splats_dont_duplicate_valid_areas(self):
        K=np.array([[80.,0,7.5],[0,80.,7.5],[0,0,1.]])
        T=np.eye(4)
        rgb=np.zeros((16,16,3),'u1')
        rgb[:8,:8]=[64,128,192]
        z=np.full((16,16),2000,'u2')
        self.assertEqual(len(background(rgb,z,K,T)),0)
        z[:8,:8]=0
        p=background(rgb,z,K,T)
        self.assertEqual(p.shape,(1,14))
        self.assertAlmostEqual(p[0,2],2.)
        np.testing.assert_allclose(p[0,-3:],[64/255.,128/255.,192/255.])
        with self.assertRaises(ValueError):
            background(rgb,np.zeros_like(z),K,T)

    def test_pose_only_retrieval_matches_comparison_controls(self):
        d=Path(__file__).resolve().parents[1]/'results/v3i'
        def read(f):
            with (d/f).open() as s:
                return list(csv.DictReader(s))
        maps=read('control_maps.csv')
        self.assertEqual(len(maps),49)
        for r in maps:
            if r['section']=='all':
                self.assertEqual((r['views'],r['valid']),('1275','192565612'))
        for r in read('control_cross.csv'):
            if r['group']=='all':
                self.assertEqual((r['pairs'],r['matches'],r['common']),('411','15829','15806'))
        data=read('appearance.csv')
        for a,b in [('layered','photo'),('one_tier','single_rgb')]:
            original=[r for r in data if r['arm']==a]
            final=[r for r in data if r['arm']==b]
            self.assertEqual(len(original),7)
            for x,y in zip(original,final,strict=True):
                for k in x:
                    if k not in ('arm','psnr','ssim','lpips'):
                        self.assertEqual(x[k],y[k])

    def test_actual_proposals_and_source_undo(self):
        d=Path(__file__).resolve().parents[1]/'results/v3i'
        with (d/'edits.csv').open() as f:
            rows=list(csv.DictReader(f))
        fields={r['version']:r for r in rows}
        self.assertEqual(len(fields),5)
        self.assertEqual(fields['evidence']['model_sha'],fields['joint']['model_sha'])
        self.assertGreater(int(fields['evidence']['revoked']),0)
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in ('edited','drop','keep','split')),1276*204)
            self.assertEqual((int(r['calls']),int(r['stale'])),(1276,0))
            self.assertLessEqual(int(r['revoked']),int(r['edited']))
