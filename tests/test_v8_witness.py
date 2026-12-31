import unittest

import torch
from splatgain.v8_witness import evidence, revise, signed


class WitnessTests(unittest.TestCase):
    def test_front_and_hidden(self):
        masks = signed(torch.tensor([-.4, .1, .4, 9.]), .1,
                       torch.tensor([True, True, True, False]))
        self.assertEqual([q.tolist() for q in masks], [[False, True, False, False],
                         [False, False, True, False], [True, False, False, False]])

    def test_two_groups(self):
        pose = torch.eye(4).repeat(4, 1, 1)
        labels = torch.tensor([1, 0, 1, 0])
        z = torch.full((4, 7, 7), 2000, dtype=torch.int32)
        z[0] = 1000
        z[1] = 3000
        c = torch.full((4, 7, 7, 3), 204, dtype=torch.uint8)
        g = torch.zeros(2, 14)
        g[:, 2] = 2.
        g[:, 3] = 1.
        g[:, 7:10] = .01
        g[:, 10] = .8
        g[1, 0] = 100.
        obs = evidence(g, pose, (2., 2., 3., 3.), z, c, labels, count=2)
        self.assertTrue(torch.equal(obs[0, 9:13], torch.tensor([2., 1., 1., 4.])))
        self.assertEqual(obs[0, 2], 1.)
        self.assertFalse(obs[1].any())
        h = revise(g, obs, depth=True, tint=True, suppress=True, footprint=True)
        self.assertTrue(torch.equal(g[1], h[1]))
        self.assertTrue(torch.allclose(h[0, 11:], torch.full((3,), .8*2/3)))
        self.assertTrue(torch.equal(g[:, :7], h[:, :7]))
        self.assertTrue(torch.equal(g, revise(g, obs)))
        self.assertRaises(ValueError, revise, g, obs[:1])

    def test_signed_update_bound(self):
        g = torch.ones(1, 14)
        obs = torch.zeros_like(g)
        obs[0, 6] = 1.
        obs[0, 1] = 9.
        h = revise(g, obs, depth=True, suppress=True, footprint=True)
        self.assertAlmostEqual(float(h[0, 0]), 1.035, places=6)
        self.assertLess(float(h[0, 10]), 1.)
        self.assertGreater(float(h[0, 10]), 0.)


if __name__ == "__main__":
    unittest.main()
