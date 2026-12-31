import unittest
import torch

from splatgain.v8_clock import adjust, LocalAdam


class ClockTest(unittest.TestCase):
    def test_skip_inactive(self):
        p = torch.zeros((2, 2), requires_grad=True)
        opt = LocalAdam([p])
        p.grad = torch.tensor([[1., -1.], [0., 0.]])
        opt.step()
        self.assertTrue(torch.allclose(p[0], torch.tensor([-.08, .08]), atol=1.e-6))
        a = p.clone()
        p.grad.zero_()
        opt.step()
        self.assertTrue(torch.equal(a, p))
        self.assertEqual(opt.state[0][2].flatten().tolist(), [1., 0.])

    def test_pose_derivative(self):
        v = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
        t = torch.zeros(2, 6, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.equal(adjust(v, t), v))
        self.assertTrue(torch.autograd.gradcheck(lambda h: adjust(v, h), (t,)))
        a = adjust(v, t + .4)[:, :3, :3]
        self.assertTrue(torch.allclose(a.transpose(1, 2) @ a, v[:, :3, :3], atol=1.e-10))
