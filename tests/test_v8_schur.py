import unittest
import torch
from splatgain.v8_schur import eliminate, RaySolver


class SchurTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.j = torch.randn(3, 8, 6, dtype=torch.float64)
        self.y, self.b = torch.randn(2, 3, 8, dtype=torch.float64)
        self.w, self.l, self.m, self.prior = .1 + torch.rand(4, 3, 8, dtype=torch.float64)
        self.d = .2 + torch.rand(3, 6, dtype=torch.float64)
        self.args = (self.y, self.j, self.b, self.w, self.l, self.m, self.prior, self.d)

    def test_solve_and_leave_one(self):
        z = eliminate(*self.args)
        eye = torch.eye(8, dtype=torch.float64).expand(3, 8, 8)
        mat = torch.cat([self.j, eye, torch.diag_embed(self.b)], -1)
        tw = mat.transpose(-2, -1) * self.w[:, None]
        reg = torch.diag_embed(torch.cat([self.d, self.l, self.m], -1))
        extra = torch.cat([torch.zeros_like(self.d), torch.zeros_like(self.y), self.m*self.prior], -1)
        full = torch.linalg.solve(tw @ mat + reg, tw @ self.y[:, :, None] + extra[:, :, None])
        torch.testing.assert_close(full[:, :, 0], torch.cat([z.twist, z.old, z.new], -1),
                                   rtol=1.e-11, atol=1.e-11)
        self.assertTrue((z.leverage < 1.).all())
        for i in range(8):
            mask = torch.arange(8) != i
            other = eliminate(*[v[:, mask] for v in self.args[:-1]], self.d)
            residual = self.y[:, i] - self.b[:, i]*self.prior[:, i] - (self.j[:, i]*other.twist).sum(-1)
            torch.testing.assert_close(z.leave_out[:, i], residual, atol=1.e-11, rtol=1.e-11)

    def test_grad_and_fixed(self):
        p = self.prior.clone().requires_grad_()
        fn = lambda x: eliminate(*self.args[:6], x, self.d).new
        self.assertTrue(torch.autograd.gradcheck(fn, (p,)))
        z = eliminate(*self.args, movable=False)
        self.assertFalse(z.twist.any())
        self.assertFalse(z.cross.any())

    def test_group_permutation(self):
        x = torch.randn(3, 8, 12)
        r, j, b = [a.float() for a in self.args[:3]]
        order = torch.randperm(8)
        for kind in ("pool", "outer", "plain", "joint"):
            model = RaySolver(kind, 12, width=32, heads=4, layers=2)
            out, score = model(x, r, j, b)
            p, s = model(x[:, order], r[:, order], j[:, order], b[:, order])
            torch.testing.assert_close(out.twist, p.twist, atol=2.e-5, rtol=1.e-4)
            torch.testing.assert_close(out.new[:, order], p.new, atol=2.e-5, rtol=1.e-4)
            torch.testing.assert_close(score[:, order], s, atol=2.e-5, rtol=1.e-4)
            (score.square().mean()+out.new.square().mean()+out.old.square().mean()).backward()
            self.assertTrue(all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None))
            if kind == "joint":
                self.assertGreater(float(model.blocks[-1].scale.grad.norm()), 0.)


if __name__ == "__main__":
    unittest.main()
