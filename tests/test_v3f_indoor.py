"""Regression checks for the autonomous corridor protocol."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.v3f_live import manifest, update_support
from experiments.v3f_paths import coverage, query_cameras, score, rigid_check
from experiments.v3f_revisit import consensus, pair_windows
from experiments.v3e_measure import FRAMES


class IndoorAutonomous(unittest.TestCase):
    def test_final_maps_and_paired_support(self):
        from experiments.v3e_rules import decompose
        root = Path(__file__).resolve().parents[1]/'results/v3f'
        def table(name):
            with (root/(name+'.csv')).open() as f:
                return list(csv.DictReader(f))
        geo = table('geometry')
        self.assertEqual(len(geo), 84)
        for cell, saved in zip(decompose(geo), table('rules'), strict=True):
            self.assertEqual({k: str(v) for k,v in cell.items()}, saved)
        for r in table('common_views'):
            n = 1275 if r['case']=='all' else 1270
            self.assertEqual(int(r['views']), n)
            if r['case']=='all':
                original, = [v for v in geo if v['rule']==r['renderer']
                             and v['arm']==r['arm'] and v['section']=='all']
                for key in ['ok2_pct','ok10_pct','mae_cm','common_cm']:
                    self.assertAlmostEqual(float(r[key]),float(original[key]))
        for r in table('process'):
            self.assertEqual(int(r['integrations']),3827)
            self.assertAlmostEqual(float(r['frames_per_s'])*float(r['total_s']),int(r['poses']))
        for r in table('wins'):
            self.assertEqual(sum(int(r[k]) for k in ['sg_higher10','go_higher10','tie10']),1275)

    def test_indoor_field_coverage_and_revisit_ledger(self):
        root = Path(__file__).resolve().parents[1]/'results/v3f'
        def table(path):
            with (root/path).open() as f:
                return list(csv.DictReader(f))
        coverage_rows = table('coverage.csv')
        self.assertEqual(len(coverage_rows),6)
        for row in coverage_rows:
            self.assertEqual(int(row['offered']),8929)
            self.assertEqual(int(row['missing'])+int(row['poses']),8929)
            expected = {'original':(979,420,138), 'sg':(8923,3827,1270), 'go':(8929,3827,1275)}
            self.assertEqual(tuple(int(row[k]) for k in ('poses','integrated','queries')),
                             expected[row['arm']])
        for row in table('trajectories.csv'):
            self.assertEqual((int(row['common']), int(row['pairs_1s'])), (8923,7619))
        local, = table('local.csv')
        for arm in ('sg','go'):
            repeats = [r for r in table('repeat_summary.csv') if r['arm']==arm]
            total, = [r for r in repeats if r['pair']=='all']
            self.assertEqual(int(local['paired']),int(total['pairs']))
            self.assertEqual(sum(int(r['pairs']) for r in repeats if r['pair']!='all'),
                             int(total['pairs']))
            self.assertAlmostEqual(float(total['median_m']),
                                   float(table('revisit_check.csv')[0][arm+'_m']))

    def test_paired_views_are_by_availability_not_accuracy(self):
        from experiments.v3f_common import paired_query_ids
        a = np.full((10204, 4, 4), np.nan)
        a[list(FRAMES)] = np.eye(4)
        b = a.copy()
        b[12, :3, 3] = 999.
        b[4] = np.nan
        a[20] = np.nan
        self.assertEqual(paired_query_ids([a, b]), [k for k in FRAMES if k not in (4, 20)])
        b[28,0,1] = np.nan
        with self.assertRaises(ValueError):
            paired_query_ids([a,b])

    def test_retry_rejects_inconsistent_rays_and_long_gaps(self):
        from types import SimpleNamespace
        from splatgain.v3f_retry import retry
        from splatgain.odometry import motion
        a, b = SimpleNamespace(time=0.), SimpleNamespace(time=.04)
        x = motion(np.array([.02, 0, 0]),np.zeros(3))
        y = motion(np.array([.21, 0, 0]),np.zeros(3))
        meta = dict(status='accepted', inliers=22)
        with patch('splatgain.v3f_retry.register', side_effect=[(x,meta),(y,meta)]*2):
            self.assertIsNone(retry(a,b)[0])
        with patch('splatgain.v3f_retry.register', return_value=(x,meta)):
            np.testing.assert_allclose(retry(a,b)[0],x)
        b.time = 1.
        self.assertIsNone(retry(a,b)[0])

    def test_weak_wall_cannot_issue_a_prediction_as_a_pose(self):
        from splatgain.v3f_retry import RetryTracker
        from splatgain.odometry import Observation
        tr = RetryTracker()
        obs = lambda t: Observation(t,np.eye(3),np.zeros((40,60),'u1'),np.ones((40,60),'f'))
        tr.push(obs(0.))
        tr.velocity = np.array([1.,0.,0.,0.,0.,0.])
        b = obs(.04)
        self.assertIsNone(tr.push(b)[0])
        self.assertTrue(tr.coast(b,1))
        self.assertAlmostEqual(tr.pose[0,3], .04)
        self.assertFalse(tr.coast(obs(.08),5))
        self.assertFalse(tr.coast(obs(.28),2))

    def test_disparity_uses_recorded_units_and_no_pose(self):
        from experiments.v3d_rectify import dense_right
        img = np.tile(np.arange(200,dtype='u1'), (32,1))
        mm = np.full_like(img,2000,dtype='u2')
        a = dense_right(img,mm,fx=460.,depth_scale=1000.)
        b = dense_right(img,mm*5,fx=460.)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(a[:,30:155],img[:,30:155]+17,atol=1)
        with self.assertRaises(ValueError):
            dense_right(img,mm,depth_scale=0)

    def test_no_reference_field_and_no_query_input(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            def write(injected=False, query=False):
                with (p/'list.csv').open('w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['id','t','d','map','valid','sha']+(['T_wc'] if injected else []))
                    for k in range(10204):
                        if k % 8 != 4 or query:
                            w.writerow([k, 100*k, 100*k+5, int(k % 8 in (0,3,6)), 10,'a'])
            write()
            stamps = manifest(p)
            self.assertEqual(len(stamps), 8929)
            self.assertFalse(set(stamps).intersection(FRAMES))
            self.assertEqual(sum(i % 8 in (0,3,6) for i in stamps), 3827)
            write(True)
            with self.assertRaises(ValueError):
                manifest(p)
            write(query=True)
            with self.assertRaises(ValueError):
                manifest(p)

    def test_interpolate_each_pose_stream_and_keep_its_failure(self):
        a, b = np.eye(4), np.eye(4)
        b[:3,:3] = Rotation.from_euler('z',90,degrees=True).as_matrix()
        b[0,3] = 4
        t = np.array([0, 25000000, 100000000])
        q = query_cameras({0:a,2:b},t,[1])[1]
        self.assertAlmostEqual(q[0,3],1.)
        self.assertAlmostEqual(Rotation.from_matrix(q[:3,:3]).magnitude(),np.pi/8)
        self.assertFalse(query_cameras({0:a},t,[1]))
        self.assertFalse(query_cameras({0:a,2:b},t*2,[1]))
        with self.assertRaises(ValueError):
            query_cameras({1:q},t,[1])
        with self.assertRaises(ValueError):
            rigid_check({1:np.diag([-1.,1.,1.,1.])})

    def test_absences_are_not_implicit_successes(self):
        c = coverage(range(9), {0,1,4,5})
        self.assertEqual([c[k] for k in ['poses','missing','missing_runs','longest_missing','resumed']],
                         [4,5,2,3,1])

    def test_global_rigid_motion_does_not_hide_scale_error(self):
        T = np.repeat(np.eye(4)[None], 61, axis=0)
        T[:,0,3] = np.linspace(0,2,61)
        t = np.arange(len(T))*33333000
        keys = list(range(len(T)))
        est = T.copy()
        est[:,0,3] += 18.
        metrics, _, _ = score(dict(enumerate(est)),T,keys,t)
        self.assertAlmostEqual(metrics['ate_rmse_m'],0.)
        self.assertAlmostEqual(metrics['rpe_1s_m'],0.)
        est[:,0,3] += T[:,0,3]
        metrics, _, _ = score(dict(enumerate(est)),T,keys,t)
        self.assertGreater(metrics['ate_rmse_m'],0.5)
        self.assertAlmostEqual(metrics['rpe_1s_m'],1.)

    def test_geometric_pair_filter_excludes_inconsistent_points(self):
        x = np.random.default_rng(8).normal(size=(34,3))
        y = x@Rotation.from_rotvec([.1,.3,-.2]).as_matrix()+[1,0,2]
        y[-7:] += 10
        used = consensus(x,y,122)
        self.assertEqual(used.sum(),27)
        self.assertFalse(used[-7:].any())
        jobs=list(pair_windows())
        self.assertEqual(len(jobs),574)
        self.assertTrue({j for _,k,group in jobs for j in [k]+group}.issubset(FRAMES))

    def test_fixed_association_correction(self):
        points = np.array([[1.,0.,0.],[0.,0.,1.]])
        T = np.eye(4)
        T[0,3] = .08
        diff = update_support(points,T,np.eye(4),np.array([1,4]))
        np.testing.assert_allclose(diff[:,0],[.08,.02])
