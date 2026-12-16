import unittest
from pathlib import Path
import csv
import json
from experiments.v3_external_recover import allocate_next


class IndependentRuns(unittest.TestCase):
    def test_splatam_receipts(self):
        root = Path(__file__).resolve().parents[1]/'results/v3'
        for name, arm in [('supplied', 'supplied'), ('c0', 'C0')]:
            folder = root/'external/splatam'/name
            with (root/'bench/queries.csv').open() as f:
                same = [(r['index'], r['valid']) for r in csv.DictReader(f)
                        if r['sequence']=='rgbd_dataset_freiburg1_desk' and r['arm']==arm]
            with (folder/'views.csv').open() as f:
                data = list(csv.DictReader(f))
            with (folder/'summary.csv').open() as f:
                a, b = csv.DictReader(f)
            self.assertEqual(a['input_frames'], '72')
            self.assertLess(float(a['max_pose_err']), 1e-4)
            self.assertEqual(a['mean_points'], b['mean_points'])
            for projection in ['bounded', 'raw']:
                self.assertEqual([(r['index'], r['valid']) for r in data
                                  if r['projection']==projection], same)

    def test_camera_guard_only_at_known_location(self):
        s = 'if(frame_){\n              frame_->vecDepthFrames.push_back(posedCameraMeasurements);'
        changed = allocate_next(s)
        self.assertIn('blocking_ && gtPoses_', changed)
        self.assertTrue(changed.endswith(s))
        for value in ('', s+s):
            with self.assertRaises(ValueError):
                allocate_next(value)

    def test_all_attempts_and_external_support(self):
        root = Path(__file__).resolve().parents[1]/'results/v3'
        def rows(p):
            with p.open() as f:
                return list(csv.DictReader(f))
        baseline = rows(root/'bench/queries.csv')
        for name in ['1_desk', '1_xyz', '1_desk2', '1_room']:
            folder = root/'external'
            if name != '1_desk':
                folder = folder/name
            ledger = json.loads((folder/'receipts.json').read_text())
            expected = [v for v in baseline if v['sequence'].endswith('freiburg'+name) and v['arm']=='supplied']
            views = rows(folder/'views.csv')
            self.assertEqual(len(ledger), {'1_desk':16, '1_xyz':8, '1_desk2':16, '1_room':12}[name])
            for row in ledger:
                self.assertTrue(all(i%8 == 0 and (i+1)%40 != 0 for i in row['ids']))
                if row['status'] != 'ok':
                    self.assertEqual(row['error'], 'CalledProcessError')
                    continue
                if row['mode'].startswith('reopen'):
                    self.assertEqual(row['integrated_ids'], row['ids'])
                    self.assertEqual(row['dropped_ids'], [])
                for projection in ['bounded', 'raw']:
                    got = [v for v in views if v['projection']==projection and v['poses']==row['poses']
                           and v['mode']==row['mode'] and int(v['post'])==row['post']
                           and v.get('attempt')==row.get('attempt')]
                    self.assertEqual([(v['index'], v['valid']) for v in got],
                                     [(v['index'], v['valid']) for v in expected])
