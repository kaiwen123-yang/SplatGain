"""Small numerical checks for D1-D7. Data-free, including CPU-only runs."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from splatgain.real.sequence import Frame
from splatgain.seedmap import SeedMap
from splatgain.v3_map import (
    Keyframes, WindowAdam, calibrate, evidence, parameters, schedule, snapshot,
    ssim_loss, surface_loss,
)
from splatgain.v3_map_edits import merges, restructure, split_axes


def frame(i=0):
    k = np.array([[10., 0., 4.], [0., 10., 4.], [0., 0., 1.]])
    return Frame(str(i), float(i), k, np.eye(4), np.full((9, 9, 3), .4, np.float32),
                 np.ones((9, 9), np.float32))


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.model = SeedMap()
        self.model.update(frame())
        self.p = parameters(self.model, device="cpu")
        self.window = Keyframes.from_frames([frame(i) for i in range(4)], device="cpu")

    def test_no_leak_and_fixed_readout(self):
        old = self.model.fingerprint
        self.p["rgb"].add_(.02)
        s = snapshot(self.model, self.p, fixed_rotation=True)
        self.assertEqual(old, self.model.fingerprint)
        self.assertNotEqual(s.fingerprint, old)
        torch.testing.assert_close(s.field.orientation, self.model.field.orientation)
        with self.assertRaises(ValueError):
            Keyframes.from_frames([frame(2), frame(1)], "cpu")

    def test_scheduling(self):
        for k in [1, 2, 3, 4, 72, 99]:
            order = schedule([frame(i) for i in range(k)], 64)
            self.assertEqual(set(sum(order, [])), set(range(k)))
            self.assertTrue(all(len(x) == len(set(x)) for x in order))

    def test_free_space_votes(self):
        # Centre, foreground floater, hidden background, and unobserved.
        x = torch.tensor([[0., 0., 1.], [0., 0., .8], [0., 0., 1.2], [3., 0., 1.]])
        ev = evidence(x, self.window)
        self.assertEqual(ev.support.tolist(), [4, 0, 0, 0])
        self.assertEqual(ev.free.tolist(), [0, 4, 0, 0])
        self.assertEqual(ev.occluded.tolist(), [0, 0, 4, 0])
        p = dict(log_scale=torch.zeros_like(x), opacity_logit=torch.ones(4))
        calibrate(p, ev)
        self.assertTrue(torch.equal(p["opacity_logit"] < 1, ev.free > 0))
        self.window.z[:, 5, 5] = 0
        self.assertEqual(evidence(x, self.window).free[1], 0)

    def test_gradient_and_censoring(self):
        torch.manual_seed(4)
        old = torch.rand(1, 7, 7, 3, dtype=torch.float64)
        new = (old*.9).requires_grad_()
        grad = torch.autograd.grad(ssim_loss(new, old), new)[0]
        v = torch.rand_like(new)
        eps = 1.e-5
        fd = (ssim_loss(new+eps*v, old)-ssim_loss(new-eps*v, old))/(2*eps)
        torch.testing.assert_close((grad*v).sum(), fd, atol=1.e-7, rtol=1.e-5)
        z = torch.ones(1, 5, 5)
        z[:, :2] = 2.
        self.assertEqual(surface_loss(z, 1.5*z, z > 0), 0.)
        self.assertEqual(surface_loss(z, z, z < 0), 0.)

    def test_splits_preserve_moments(self):
        ids = torch.tensor([0, 40])
        dx, ls = split_axes(self.p, ids)
        before = self.p["log_scale"][ids, 0].exp().square()
        torch.testing.assert_close(dx.square().sum(-1)+ls[:, 0].exp().square(), before)
        c = self.p["center"][ids]
        torch.testing.assert_close(((c+dx)+(c-dx))*.5, c)

    def test_nonoverlapping_merges_and_budget(self):
        self.p["center"][1:4] = self.p["center"][0]
        a, b = merges(self.p, torch.ones(81, dtype=torch.bool))
        self.assertEqual(len(a), 1)
        self.assertEqual((a.item(), b.item()), (0, 1))
        ev = evidence(self.p["center"], self.window)
        ev.free[6:10] = 5
        ev.support[6:10] = 0
        ev.boundary[20:30] = 4
        with patch("splatgain.v3_map_edits.propose", return_value=None):
            p, counts, stable, info = restructure(self.p, self.model.counts, ev, self.window)
        self.assertEqual(info, dict(merged=1, pruned=4, split=2, born=0))
        self.assertEqual(len(np.unique(stable["stable"])), len(counts))
        self.assertEqual(len(snapshot(self.model, p, counts).counts), 78)

    def test_inactive_rows(self):
        ev = evidence(self.p["center"], self.window)
        ev.recent[:10] = 0
        opt = WindowAdam(self.p, 7, ev)
        before = self.p["rgb"].clone()
        with patch("splatgain.v3_map.objective", side_effect=lambda p, *args: p["rgb"].mean()):
            opt.step(self.window)
        torch.testing.assert_close(self.p["rgb"][:10], before[:10])
        self.assertTrue((self.p["rgb"][10:] < before[10:]).all())


if __name__ == "__main__":
    unittest.main()
