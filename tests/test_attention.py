"""Deterministic CPU tests for the optional torch module."""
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
    from splatgain.attention import PoseContrastAttention


@unittest.skipIf(torch is None, "Optional PyTorch dependency unavailable")
class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, self.rng)
        torch.manual_seed(41)
        self.model = PoseContrastAttention(8, 2, pose_dim=3).double()
        self.q = torch.randn(4, 8, dtype=torch.float64)
        self.f = torch.randn(4, 18, 8, dtype=torch.float64)
        self.r = torch.randn(4, 18, dtype=torch.float64)
        self.j = torch.randn(4, 18, 3, dtype=torch.float64)
        self.p = torch.rand_like(self.r) + 0.2
        self.ref = (torch.arange(18)[None] < 12).repeat(4, 1)
        self.cand = ~self.ref

    def call(self, mode="signed"):
        return self.model(self.q, self.f, self.r, self.j, self.ref,
                          self.cand, self.p, mode=mode)

    def test_pose_shift_and_local_response(self):
        out = self.call()
        self.assertTrue(out.valid.all())
        torch.testing.assert_close(out.weights @ self.j, self.j.new_zeros(4, 2, 3))
        shift = torch.randn(4, 3, dtype=torch.float64)
        self.r += (self.j @ shift[..., None]).squeeze(-1)
        nxt = self.call()
        torch.testing.assert_close(nxt.pose, out.pose + shift)
        torch.testing.assert_close(nxt.state, out.state)
        self.r[self.cand] += 0.3
        local = self.call()
        torch.testing.assert_close(local.pose, nxt.pose)
        torch.testing.assert_close(local.contrast, out.contrast + 0.3)

    def test_external_equivalence_including_gradients(self):
        self.r.requires_grad_()
        self.j.requires_grad_()
        self.f.requires_grad_()
        self.p.requires_grad_()
        a, b = self.call(), self.call("external")
        torch.testing.assert_close(a.state, b.state)
        inputs = [self.r, self.j, self.f, self.p, *self.model.parameters()]
        left = torch.autograd.grad(a.state.square().sum(), inputs)
        right = torch.autograd.grad(b.state.square().sum(), inputs)
        for x, y in zip(left, right):
            self.assertTrue(torch.isfinite(x).all())
            torch.testing.assert_close(x, y)

    def test_rejection(self):
        self.j[0, :, 2] = self.j[0, :, 1]
        self.cand[1] = False
        self.cand[2, 0] = True
        self.j[3, 12:] *= 1e6
        out = self.call()
        self.assertFalse(out.valid.any())
        torch.testing.assert_close(out.state, self.q)
        self.assertEqual(out.weights.count_nonzero().item(), 0)
        self.assertEqual(out.contrast.count_nonzero().item(), 0)

    def test_invalid_observations_and_permutation(self):
        self.r[:, 0] = float("nan")
        self.p[:, -1] = 0
        out = self.call()
        self.assertTrue(out.valid.all())
        self.assertEqual(out.weights[:, :, [0, -1]].count_nonzero().item(), 0)
        order = torch.randperm(self.r.shape[1])
        permuted = self.model(self.q, *(x[:, order] for x in (
            self.f, self.r, self.j, self.ref, self.cand, self.p)))
        torch.testing.assert_close(out.state, permuted.state)
        torch.testing.assert_close(out.weights[:, :, order], permuted.weights)


if __name__ == "__main__":
    unittest.main()
