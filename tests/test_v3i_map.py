import csv
from pathlib import Path
import unittest
import numpy as np
from experiments.v3i_build import groups
from experiments.v3i_render import combine,rank_blocks,source_layers


class SourceMap(unittest.TestCase):
    def test_all_writes_without_queries(self):
        ids=[i for i in range(10204) if i%8 in (0,3,6)]
        poses={k:np.eye(4) for k in ids}
        chunks=list(groups(ids,poses))
        self.assertEqual(len(chunks),1276)
        self.assertEqual({i for c in chunks for i in c},set(ids))
        self.assertTrue(all(len(c)==len(set(c)) and len(c)<=7 for c in chunks))
        self.assertTrue(all(c[0]%8==3 and c[0]+5 not in c for c in chunks))

    def test_pose_selection_and_disjoint_bands(self):
        T=np.tile(np.eye(4),(90,1,1))
        T[:,0,3]=np.arange(90)
        indices=np.arange(91)*19
        result=source_layers(T,indices,T[33])
        self.assertEqual([v[0] for v in result],[33,32,34])
        layers=list(rank_blocks(T,T[33],indices))
        self.assertEqual([len(k) for k in layers],[1,2,6,18,54])
        self.assertEqual(len({q[0] for group in layers for q in group}),81)

    def test_use_local_depth_above_threshold(self):
        import torch
        a=torch.full((2,4),.4)
        b=torch.full((2,4),.3)
        a[:,3]=4
        b[:,3]=1
        v,u=combine(a,torch.tensor([[.9],[.8]]),b,torch.tensor([[.4],[.5]]))
        self.assertEqual(v[:,3].tolist(),[4,1])
        torch.testing.assert_close(u,torch.tensor([[.9],[.5]]))

    def test_reproduced_controls(self):
        path=Path(__file__).resolve().parents[1]/'results'
        def read(file):
            with file.open() as f:
                return list(csv.DictReader(f))
        before={r['arm']:r for r in read(path/'v3h/maps.csv') if r['section']=='all'}
        after={r['arm']:r for r in read(path/'v3i/initial_maps.csv') if r['section']=='all'}
        self.assertEqual(len(after),7)
        for k in ('rich8','go_shared'):
            for name in ('valid','hits','psnr','mae_cm','ok10_pct','lpips','ssim'):
                self.assertEqual(after[k][name],before[k][name])
        for r in read(path/'v3i/initial_paired.csv'):
            self.assertAlmostEqual(100*(int(r['fixed'])-int(r['broken']))/192565612,float(r['net_pp']))
