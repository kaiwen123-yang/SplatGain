import torch
import unittest

from splatgain.v8_rendered import grid, quantize
from splatgain.v8_apply import aggregate


class QuantizedGradient(unittest.TestCase):
    def test_grid(self):
        a = torch.tensor([.1, .7, 0., 1.], requires_grad=True)
        b = grid(a, 255.)
        torch.testing.assert_close(b, (a*255.).round()/255.)
        b.sum().backward()
        self.assertTrue(torch.equal(a.grad, torch.ones_like(a)))

    def test_constant_bound(self):
        x = torch.ones(2, 14)
        x[:, 7:10] = .02
        y = x.clone()
        y[:, 0] += .4
        edited, = quantize([y], [x])
        self.assertTrue(torch.equal(edited[:, 0], x[:, 0]))
        self.assertTrue(torch.isfinite(edited).all())

    def test_physical_average(self):
        index = torch.tensor([[1, 1, 2]])
        values = torch.tensor([[[.5], [.25], [.1]]], requires_grad=True)
        val, count = aggregate(index, values, 4)
        self.assertEqual(count.tolist(), [0, 2, 1, 0])
        self.assertAlmostEqual(float(val[1].detach()), .375)
        val.sum().backward()
        self.assertEqual(values.grad.flatten().tolist(), [.5, .5, 1.])


if __name__ == "__main__":
    unittest.main()
