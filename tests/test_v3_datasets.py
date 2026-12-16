import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from splatgain.v3 import datasets


class InputProtocols(unittest.TestCase):
    def test_replica_ordinals_and_pose_isolation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'results').mkdir()
            for i in range(2):
                (root/f'results/frame{i:06d}.jpg').touch()
                (root/f'results/depth{i:06d}.png').touch()
            rows, counts = datasets.pairs(root)
            self.assertEqual(counts['pairs'], 2)
            entry = json.loads(rows[0][2])
            self.assertEqual(entry['depth_scale'], 6553.5)
            self.assertEqual(entry['K'][0], [600., 0., 599.5])
            self.assertNotIn('pose', entry)
            poses = np.repeat(np.eye(4)[None], 2, axis=0)
            poses[1, 0, 3] = .3
            np.savetxt(root/'traj.txt', poses.reshape(2, -1))
            np.testing.assert_array_equal(datasets.poses(root, [1])[1], poses[1])
            (root/'results/frame000001.jpg').rename(root/'results/frame000003.jpg')
            with self.assertRaises(ValueError):
                datasets.pairs(root)

    def test_tum_camera_intervention_does_not_mutate_default(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'rgbd_dataset_freiburg2_xyz'
            root.mkdir()
            for name in ('rgb', 'depth'):
                (root/(name+'.txt')).write_text('1.0 '+name+'.png\n')
            def fx(override):
                rows, _ = datasets.pairs(root, calibrated=override)
                return json.loads(rows[0][2])['K'][0][0]
            self.assertEqual([fx(False), fx(True), fx(False)], [525., 520.9, 525.])
