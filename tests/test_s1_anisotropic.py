"""Independent projection, derivative, visibility and camera/map gauge checks."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from experiments.s1_anisotropic import (
        CAMERA, DTYPE, combine, derivative_check, predict, ranks, sample, solve,
    )
    from splatgain.anisotropic import Gaussians, Pinhole, render, rigid, rotation_vector


@unittest.skipUnless(torch is not None, "Optional PyTorch dependency unavailable")
class AnisotropicChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.camera = Pinhole(5, 5, 10., 10., 2., 2.)
        self.zero = torch.zeros(6, dtype=DTYPE)
        self.pose = rigid(self.zero)
        self.field = Gaussians(
            torch.tensor([42, 13]), self.zero.new_tensor([[0., 0., 2.], [0., 0., 2.]]),
            torch.eye(3, dtype=DTYPE).expand(2, 3, 3),
            self.zero.new_tensor([.2, .1, .05]).log().expand(2, 3),
            self.zero.new_zeros(2), self.zero.new_tensor([[1., 0., 0.], [0., 0., 1.]]))

    def draw(self, field):
        return render(field, self.pose, self.camera, background=(0., 0., 0.))

    def test_sorted_tie_and_storage_order(self):
        image = self.draw(self.field)
        self.assertEqual(image.sorted_ids.tolist(), [13, 42])
        self.assertEqual(image.rgb[2, 2].tolist(), [.25, 0., .5])
        self.assertEqual(float(image.opacity[2, 2]), .75)
        self.assertEqual(float(image.depth_moment[2, 2]), 1.5)
        self.assertEqual(float(image.surface_depth[2, 2]), 2.)
        reverse = self.draw(Gaussians(**{k:v.flip(0) for k, v in vars(self.field).items()}))
        for name, value in vars(image).items():
            torch.testing.assert_close(value, getattr(reverse, name))
        with self.assertRaises(ValueError):
            replace(self.field, ids=torch.tensor([1, 1]))

    def test_near_culling_before_division_and_depth_order_flip(self):
        center = self.field.center.clone()
        center[:, 2] = self.zero.new_tensor([0., self.camera.near])
        image = self.draw(replace(self.field, center=center))
        self.assertEqual(len(image.sorted_ids), 0)
        for key in ("rgb", "surface_depth", "depth_moment", "opacity"):
            self.assertEqual(float(getattr(image, key).abs().max()), 0.)
        center[:, 2] = self.zero.new_tensor([2., 2.000001])
        image = self.draw(replace(self.field, center=center))
        self.assertEqual(image.rgb[2, 2].tolist(), [.5, 0., .25])
        self.assertEqual(float(image.surface_depth[2, 2]), 2.)

    def test_elliptical_axes_and_offscreen_support(self):
        center = self.field.center.clone()
        center[1, 2] = -1.
        field = replace(self.field, center=center)
        alpha = self.draw(field).opacity
        # Perspective footprint at z=2 has projected std devs 1 and 1/2 pre-blur.
        self.assertAlmostEqual(float(alpha[2, 3]), .5*math.exp(-.5/1.09))
        self.assertAlmostEqual(float(alpha[3, 2]), .5*math.exp(-.5/.34))
        rot = rotation_vector(self.zero.new_tensor([0., 0., math.pi/2]))
        turned = replace(field, orientation=rot @ field.orientation)
        torch.testing.assert_close(self.draw(turned).opacity, alpha.T)
        center[0, 0] = .6
        self.assertGreater(float(self.draw(field).opacity[2, -1]), .1)

    def test_autograd_all_geometry_columns(self):
        field = sample(4819)[0]
        audit = derivative_check(field)
        self.assertEqual(audit["columns"], 162)
        self.assertEqual(audit["scalar_checks"], 162*CAMERA.width*CAMERA.height*4)
        self.assertLess(max(max(by_channel.values()) for by_channel in audit["max_abs"].values()), 1.e-7)

    def test_pose_vs_map_rank_and_anchor_recovery(self):
        field, delta, _ = sample(4819)
        a = torch.cat((delta, self.zero))
        b = torch.cat((self.zero, delta))
        pose = predict(field, a, "joint")
        block = predict(field, b, "joint")
        self.assertTrue(torch.equal(pose, block))
        self.assertEqual({k:v["rank"] for k, v in ranks(field).items()},
                         {"joint": 6, "anchor": 12, "free": 12})
        for target in (a, b):
            history = predict(field, target, "anchor")[len(pose):]
            estimate = torch.cat(solve(field, "anchor", pose, history))
            torch.testing.assert_close(estimate, target, atol=1.e-4, rtol=0.)

    def test_medoid_uses_only_proposed_updates(self):
        field, delta, _ = sample(4819)
        proposals = [(self.zero, delta), (self.zero, self.zero), (delta, delta*.01)]
        idx, spread, values = combine(field, proposals)
        self.assertEqual(idx, 2)
        self.assertGreater(spread, 1.)
        torch.testing.assert_close(values["medoid"][1], delta*.01)
        torch.testing.assert_close(values["average"][1], delta*(1.01/3))


if __name__ == "__main__":
    unittest.main()
