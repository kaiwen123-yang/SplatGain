"""Check the small RGB-D map independently of the two development clips."""
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from experiments.s1_seedmap import build, score
    from splatgain.real.sequence import Frame
    from splatgain.seedmap import SeedMap


def plane(i, z=2., color=.35):
    k = np.array([[10., 0., 4.], [0., 10., 3.], [0., 0., 1.]])
    t = np.array([[0., -1., 0., 1.], [1., 0., 0., -2.],
                  [0., 0., 1., .1], [0., 0., 0., 1.]])
    return Frame(str(i), float(i), k, t, np.full((7, 9, 3), color, dtype=np.float32),
                 np.full((7, 9), z, dtype=np.float32))


@unittest.skipUnless(torch is not None, "Optional PyTorch dependency unavailable")
class SeedMapChecks(unittest.TestCase):
    def test_backproject_rotated_pose_and_nonempty_render(self):
        mapper = SeedMap()
        frame = plane(1)
        self.assertEqual(float(mapper.render(frame).opacity.max()), 0.)
        event = mapper.update(frame)
        self.assertEqual((event["added"], event["measured_normals"]), (63, 35))
        # Pixel (5, 3) is displaced 20 cm along the camera x-axis = world y.
        np.testing.assert_allclose(mapper.field.center[3*9+5].numpy(), [1., -1.8, 2.1])
        np.testing.assert_allclose(mapper.field.orientation[31].numpy(), frame.pose[:3, :3])
        self.assertTrue(np.allclose(mapper.render(frame).surface_depth.numpy(), frame.depth))
        self.assertTrue(torch.all(mapper.field.log_scale[:, 2] < mapper.field.log_scale[:, 0]))

    def test_empty_pixels_and_association_cap(self):
        mapper = SeedMap()
        invalid = plane(1, 0.)
        invalid.depth[0, :3] = [np.nan, np.inf, -1.]
        self.assertEqual(mapper.update(invalid)["points"], 0)
        self.assertEqual(mapper.update(plane(2))["points"], 63)
        event = mapper.update(plane(3, 3.))
        self.assertEqual((event["matched"], event["candidates"], event["added"]), (0, 63, 48))
        self.assertEqual(len(mapper.counts), 111)

    def test_color_and_geometry_fusion_and_old_state_immutability(self):
        mapper = SeedMap()
        mapper.update(plane(1, 2., .2))
        frozen = mapper.field
        event = mapper.update(plane(2, 2.04, .6))
        self.assertEqual((event["matched"], event["added"]), (63, 0))
        self.assertTrue(np.all(mapper.counts == 2))
        np.testing.assert_allclose(frozen.rgb.numpy(), .2)
        np.testing.assert_allclose(mapper.field.rgb.numpy(), .4)
        np.testing.assert_allclose(mapper.field.center[:, 2].numpy(), 2.12, atol=1.e-6)
        state = mapper.fingerprint
        with self.assertRaises(ValueError):
            mapper.update(plane(2))
        self.assertEqual(state, mapper.fingerprint)

    def test_query_pixels_and_masks_absent_from_prediction(self):
        mapper = SeedMap()
        mapper.update(plane(1))
        valid = plane(2)
        junk = replace(valid, rgb=valid.rgb*np.nan, depth=valid.depth*np.nan,
                       mask=np.ones(valid.size, dtype=bool))
        state = mapper.fingerprint
        for iso, volume in ((False, False), (True, False), (True, True)):
            a, b = (mapper.render(f, isotropic=iso, equal_volume=volume) for f in (valid, junk))
            torch.testing.assert_close(a.rgb, b.rgb)
            torch.testing.assert_close(a.surface_depth, b.surface_depth)
        self.assertEqual(state, mapper.fingerprint)

    def test_snapshot_and_continuation_with_matches_and_births(self):
        mapper = SeedMap()
        mapper.update(plane(1))
        mapper.update(plane(2, 2.02))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.npz"
            mapper.save(path)
            resumed = SeedMap.load(path)
            with self.assertRaises(FileExistsError):
                mapper.save(path)
        self.assertEqual(mapper.fingerprint, resumed.fingerprint)
        for frame in (plane(3, 2.01), plane(4, 1.75), plane(5, 1.72)):
            self.assertEqual(mapper.update(frame), resumed.update(frame))
            self.assertEqual(mapper.fingerprint, resumed.fingerprint)

    def test_frozen_prefix_and_temporal_guard(self):
        maps = [plane(i, 2.+.005*i) for i in (1, 2, 3, 5, 6, 7)]
        with TemporaryDirectory() as folder:
            states, events, replay = build(maps, folder)
        self.assertEqual(states[0][0].fingerprint, events[2]["state"])
        self.assertEqual(replay["matched_suffix_states"], 3)
        self.assertFalse(torch.equal(states[0][0].field.center, states[0][1].field.center))
        view, pairs = score(*states[0], plane(4), 0)
        self.assertEqual(view["after"], 3)
        self.assertEqual(pairs["radius_10cm"]["regions"]["full"]["valid_depth"], 63)
        with self.assertRaises(ValueError):
            score(*states[1], plane(4), 1)


if __name__ == "__main__":
    unittest.main()
