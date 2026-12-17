import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from experiments.v3d_input import records,virtual_right,BASELINE
from experiments.v3d_rectify import dense_right
from experiments.v3d_run import command
from experiments.v3b_report import read
from experiments.v3d_track import match,measures,parse
from experiments.v3d_paths import rigid
from experiments.v3d_verify import BASE,check,aggregate
from splatgain.v3.tum import K


class AutonomousChecks(unittest.TestCase):
    def test_final_seven_systems(self):
        from experiments.v3d_run import ORDER
        pairs=[check(BASE/s,s) for s in ORDER]
        self.assertEqual(sum(int(r[0]['attempts']) for r in pairs),12028)
        self.assertEqual(sum(int(r[0]['common']) for r in pairs),11327)
        for arm in (0,1):
            self.assertEqual(sum(int(r[arm]['integrated']) for r in pairs),1543)
            self.assertEqual(sum(int(r[arm]['scored']) for r in pairs),287)
            for pair in pairs:
                r=pair[arm]
                missing=[int(i) for i in r['missing_indices'].split()]
                self.assertTrue(all(i>8*(int(r['scheduled'])-1) for i in missing))
        for expected,stored in zip(aggregate(pairs),read(BASE/'macro.csv'),strict=True):
            self.assertEqual(expected['metric'],stored['metric'])
            for k in ['sg','go','sg_minus_go','ratio']:
                self.assertAlmostEqual(expected[k],float(stored[k]))

    def test_closed_fr1_systems(self):
        pairs=[check(BASE/s,s) for s in ('1_desk','1_xyz','1_desk2','1_room')]
        for row in aggregate(pairs):
            self.assertEqual(row['scenes'],4)
        self.assertEqual(sum(int(r[1]['missing']) for r in pairs),21)
        for a,b in pairs:
            self.assertEqual(float(a['elapsed_s']),a['without_adapter_s'])
            self.assertLess(b['without_adapter_s'],float(b['elapsed_s']))
            self.assertGreater(b['adapter_s'],0)

    def test_tracking_repeatability(self):
        p=Path(__file__).resolve().parents[1]/'results/v3d/replay/check.csv'
        repeated=read(p)
        self.assertEqual(len(repeated),8)
        self.assertEqual({r['scene'] for r in repeated},{'1_room','2_desk','2_xyz','3_long_office_household'})
        for r in repeated:
            self.assertEqual(r['repeat_sha'],r['formal_sha'])
            self.assertEqual(r['common'],r['formal'])
            self.assertEqual(float(r['max_element']),0.)

    def test_independent_sensor_seals(self):
        base=Path(__file__).resolve().parents[1]/'results/v3d'
        initial=list(base.glob('1_*/contract.csv'))
        self.assertEqual(len(initial),4)
        for path in base.glob('*/contract.csv'):
            sg,go=read(path)
            a,b=read(path.parent/'tracking.csv')
            self.assertEqual(sg['input_sha'],go['input_sha'])
            self.assertNotEqual(sg['issued_sha'],go['issued_sha'])
            self.assertNotEqual(sg['final_sha'],go['final_sha'])
            self.assertEqual(go['regenerated_right'],go['offered'])
            self.assertEqual(a['common'],b['common'])
            for info,r in [(sg,a),(go,b)]:
                self.assertEqual(info['map_sha'],r['sha'])
                self.assertEqual(r['clients'],'1')
                self.assertEqual(int(r['attempts'])-int(r['poses']),int(r['missing']))
                self.assertEqual(int(r['integrated'])+len(r['lost_writes'].split()),int(r['scheduled']))

    def test_probe_separation(self):
        p=Path(__file__).resolve().parents[1]/'results/v3d/input'
        controls=[read(p/f'1_desk_{s}.csv')[0] for s in ('copy','sparse','stereo_wsl')]
        self.assertEqual(len({r['manifest'] for r in controls}),1)
        self.assertEqual({r['common'] for r in controls},{'555'})
        self.assertEqual({r['extra_callbacks'] for r in controls},{'1'})
        self.assertGreater(int(read(p/'1_desk2_contended.csv')[0]['clients_max']),1)
        self.assertGreater(int(read(p/'1_xyz_contended.csv')[0]['clients_max']),1)

    def test_rectified_disparity(self):
        im=np.tile(np.arange(200,dtype='uint8'),(32,1))
        z=np.full(im.shape,10000,dtype='uint16')
        disparity=K[0,0]*BASELINE/2
        right=dense_right(im,z)
        np.testing.assert_allclose(right[:,5:160].astype(float)-im[:,5:160],disparity,atol=.51)
        row=virtual_right(im,z)
        np.testing.assert_array_equal(row[:,:160],im[:,20:180])
        with self.assertRaises(ValueError):
            dense_right(im,np.zeros_like(z))

    def test_no_supplied_camera(self):
        for arm in ['sg','copy','stereo']:
            cmd=command(Path('sensors'),Path('dst'),arm)
            self.assertFalse(any(k in cmd for k in ['--gt-poses','--track','--poses','--anchors']))
        r=dict(id='3',timestamp=1.,K=K.tolist(),depth_time=1.,rgb='r',depth='d',depth_scale=5000)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'sensor.jsonl'
            for k in (dict(r,T_wc='camera'),dict(r,id='39'),dict(r,future=True)):
                p.write_text(json.dumps(k))
                with self.assertRaises(ValueError):
                    list(records(Path(d)))

    def test_timestamp_and_duplicate(self):
        clocks=[1000000000,2000000000]
        self.assertEqual(match(clocks,1000000139),0)
        with self.assertRaises(ValueError):
            match(clocks,1001000000)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            name='okvis2-slam'
            line='timestamp,x,y,z,qx,qy,qz,qw\n1000000000,0,0,0,0,0,0,1\n'
            (p/(name+'_trajectory.csv')).write_text(line+'1000000000,5,0,0,0,0,0,1\n')
            (p/(name+'-final-ba-gs_trajectory.csv')).write_text(line)
            trace=parse(p,'stereo',[dict(id='0',timestamp=1.)])
            self.assertEqual(trace['issued_duplicates'],1)
            self.assertEqual(trace['issued'][0][0,3],0)

    def test_scale_drift_counts_as_error(self):
        truth={i:np.eye(4) for i in range(4)}
        for i in truth:
            truth[i][0,3]=i
        est={i:T.copy() for i,T in truth.items()}
        for i in est:
            est[i][0,3]=i*2+4
        m=measures(est,truth,list(truth))
        self.assertAlmostEqual(m['ate_cm'],np.sqrt(1.25)*100)
        self.assertAlmostEqual(m['rpe_mm'],1000.)
        self.assertAlmostEqual(m['rpe_deg'],0.)
        loc=np.array([A[:3,3] for A in est.values()])
        gt=np.array([A[:3,3] for A in truth.values()])
        self.assertAlmostEqual(np.sqrt(np.square(rigid(loc,gt)-gt).sum(1).mean())*100,m['ate_cm'])
