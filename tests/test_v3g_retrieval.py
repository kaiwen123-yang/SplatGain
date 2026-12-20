import unittest

import numpy as np
from experiments.v3g_retrieve import banks, schedules


class BankTests(unittest.TestCase):
    def test_bounded_sampling_independent_of_future(self):
        quality = list(np.arange(1276)%21)
        standard = schedules(quality)
        offsets = schedules(quality,True)
        for i in standard:
            self.assertEqual(standard[i]['rich8'], offsets[i]['offset0'])
            for ids in list(standard[i].values())+list(offsets[i].values()):
                self.assertLessEqual(len(ids),160)
                self.assertEqual(ids,sorted(set(ids)))
                self.assertTrue(all(0<=j<i and j%8==0 for j in ids))
        for mode in (False,True):
            modified = quality[:936]+[999]*340
            self.assertEqual(schedules(modified,mode)[7488],schedules(quality,mode)[7488])

    def test_phase_replication_and_common_queries(self):
        import csv
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]/'results/v3g'
        def records(name):
            with (root/(name+'.csv')).open() as f:
                rows=list(csv.DictReader(f))
            for r in rows:
                self.assertEqual((r['pairs'],r['strong'],r['probes']),('411','163','319'))
            return {(r['bank'],r['fit']):r for r in rows}
        for a,b in [(records('graphs')['stride4','warm'],records('sensitivity')['phase0','warm']),
                    (records('sampling')['rich8','warm'],records('offsets')['offset0','warm'])]:
            for k in ('median_m','p90_m','end_m','strong_m','ate_C_m'):
                self.assertAlmostEqual(float(a[k]),float(b[k]))

    def test_strict_prefix_and_budget(self):
        for i in range(0,10204,32):
            for p in (False,True):
                for name, ids in banks(i,p).items():
                    self.assertEqual(ids, sorted(set(ids)))
                    self.assertTrue(all(j%8 == 0 and j < i for j in ids))
                    if name!='unbounded':
                        self.assertLessEqual(len(ids),160)
            self.assertEqual(banks(i)['stride4'], banks(i,True)['phase0'])
        self.assertEqual(min(banks(4000)['recent']),2720)
        self.assertEqual(len(banks(9600)['mixed']),160)

    def test_constraint_direction_and_gate(self):
        from experiments.v3g_graph import choose
        eye = np.eye(4)
        delta = eye.copy()
        delta[0,3] = 2
        row = dict(policy='stride4', i=3200, j=32, status='accepted',rank=1,
                   **{f't{i}':x for i,x in enumerate(delta[:3].ravel())})
        other = dict(row,j=64,rank=2)
        edges, ok, count = choose([other,row],{3200:delta,32:eye,64:eye},'stride4')
        self.assertEqual((len(edges),ok,count), (1,1,2))
        self.assertEqual(edges[0][:2],(32,3200))
        self.assertEqual(choose([row],{3200:eye,32:eye},'stride4')[1],0)
        with self.assertRaises(ValueError):
            choose([dict(row,j=3208)],{},'stride4')

    def test_warp_does_not_invent_missing_poses(self):
        from experiments.v3g_graph import warp, cloud_poses
        row = dict(index=0,version='final',x_m='0',y_m='0',z_m='0',
                   qx='0',qy='0',qz='0',qw='1')
        ids, poses = cloud_poses([row,dict(row,index=1,x_m=''),dict(row,index=2),dict(row,index=8)])
        self.assertEqual(list(ids),[0,2,8])
        anchors = poses[[0,-1]]
        anchors[-1,0,3] = 2
        changed = warp(ids,poses,ids[[0,-1]],anchors)
        np.testing.assert_array_equal(changed[[0,-1]],anchors)
        self.assertAlmostEqual(changed[1,0,3],.5)
