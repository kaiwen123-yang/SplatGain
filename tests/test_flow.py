"""CPU checks for the optional yaw/translation flow diagnostic."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from splatgain.flow import (YAW_SCALE, ConditionalField, conditional_path,
                                energy_score, integrate, reference_path)


@unittest.skipIf(torch is None, "Optional PyTorch dependency unavailable")
class FlowTests(unittest.TestCase):
    def test_reference_and_wrap(self):
        x = torch.tensor([[0.2, 0.45], [3.10 / YAW_SCALE, -0.2]], dtype=torch.float64)
        y = torch.tensor([[-0.4, -0.3], [-3.01 / YAW_SCALE, 0.4]], dtype=x.dtype)
        t = torch.full((2, 1), 0.38, dtype=x.dtype)
        z, v = conditional_path(x, y, t)
        for k in range(2):
            expected, speed = reference_path(x[k].numpy(), y[k].numpy(), t[k].item())
            torch.testing.assert_close(z[k], torch.from_numpy(expected))
            torch.testing.assert_close(v[k], torch.from_numpy(speed))
        self.assertLess(v[1, 0].item() * YAW_SCALE, 0.2)
        integrated = integrate(lambda *_: v, x, t, 7)
        torch.testing.assert_close(integrated, y)

    def test_score_and_shapes(self):
        # Two samples at -1 and +1 with a target at 3. U-statistic is 3 - 1.
        x = torch.tensor([[[-1., 0.], [1., 0.]]])
        truth = torch.tensor([[3., 0.]])
        torch.testing.assert_close(energy_score(x, truth), torch.tensor([2.]))
        with self.assertRaises(ValueError):
            energy_score(x[:, :1], truth)
        with self.assertRaises(ValueError):
            integrate(None, truth, truth[:, :1], 0)

    def test_gradient_through_steps(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(729)
            net = ConditionalField(12).double()
            x = torch.randn(6, 2, dtype=torch.float64)
            cue = torch.randn(6, 1, dtype=x.dtype, requires_grad=True)
            out = integrate(net, x, cue, 3)
            out.square().mean().backward()
            for p in [cue, *net.parameters()]:
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
