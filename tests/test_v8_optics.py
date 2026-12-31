import unittest

import torch

from splatgain.v8_optics import SurfaceEdits, risk


class SurfaceRisk(unittest.TestCase):
    def test_two_surfaces(self):
        # A fictitious intermediate depth earns full credit under the wrong model.
        depth = torch.tensor([2.])
        c = torch.ones(1, 3) * .1
        a = (depth - .3, c, torch.ones(1))
        b = (depth + .3, c, torch.full((1,), .5))
        mean = risk(a, b, depth, c, "average")[1]
        separate = risk(a, b, depth, c, "marginal")[1]
        self.assertLess(float(mean), .01)
        self.assertGreater(float(separate), .85)

    def test_no_observation(self):
        z = torch.ones(1)
        c = torch.ones(1, 3) * .1
        h = (z, c, z)
        for method in ("average", "marginal"):
            score, g, _ = risk(h, h, z * 0, c, method)
            self.assertEqual(float(g), 0)
            self.assertTrue(torch.isfinite(score))

    def test_edit_bounds(self):
        g = torch.ones(3, 14) * .5
        field = SurfaceEdits(g)
        self.assertTrue(torch.equal(field(), g))
        field.change.data.fill_(12.)
        out = field()
        self.assertTrue(torch.allclose(out[:, :3], g[:, :3] + .085))
        self.assertTrue(torch.equal(out[:, 3:7], g[:, 3:7]))
        self.assertTrue((out[:, 7:10] > 0).all())
        self.assertTrue((out[:, 10:] <= 1).all())


if __name__ == "__main__":
    unittest.main()
