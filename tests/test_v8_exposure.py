import unittest
import torch
from splatgain.v8_exposure import votes, revise


class ExposureTest(unittest.TestCase):
    def test_decision_sign_and_mask(self):
        z = torch.tensor([1., 1., 1., 1., 1.])
        a = torch.tensor([1., 1., 1., 1., 0.])
        true = torch.tensor([2., 1., 0., 1., 1.])
        new = torch.tensor([2., 2., 2., 1., 1.])
        color = torch.zeros(5, 3)
        d = votes((z, a), (new, color, torch.ones_like(a)), true, color, torch.ones_like(color))
        self.assertTrue(d[0, 0] > 0 and d[0, 1] == 0)
        self.assertTrue(d[1, 1] > 0 and d[1, 0] == 0)
        self.assertTrue(d[4, 0] > 0)
        self.assertFalse(d[2].any())
        self.assertEqual(float(d[3, :2].sum()), 0.)

    def test_occluded_surface_and_shift_limit(self):
        g = torch.ones(2, 14) * .5
        total = torch.zeros(2, 15)
        total[:, 2] = 10.
        total[0, 0] = total[1, 1] = 8.
        total[0, 4:7] = 1.
        x = revise(g, total, "combined")
        self.assertGreater(float(x[0, 10]), float(x[1, 10]))
        self.assertLessEqual(float((x[:, :3]-g[:, :3]).norm(dim=1).max()), .035001)
        self.assertTrue(torch.equal(x[1, :3], g[1, :3]))
