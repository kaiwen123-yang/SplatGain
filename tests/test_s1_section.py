"""Checks for anchored physical state and learned confidence on tiny sections."""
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
    from experiments.s1_section import ACTIONS, batch, score, fixed
    from splatgain.section import SectionModel, joint, remaining, ray_factors, broadcast


@unittest.skipUnless(torch is not None, "Optional PyTorch dependency unavailable")
class JointLayerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def sample(self):
        gen = torch.Generator().manual_seed(31)
        def draw(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.double)
        A = draw(2, 7, 3)
        A[0, :, 0] = A[0, :, 1]
        return draw(2, 7), A, draw(2, 7, 2), ACTIONS.double(), draw(2, 7).exp(), draw(2, 3).exp()

    def test_external_solve_including_rank_deficient(self):
        r, A, B, acts, w, d = self.sample()
        g, x = joint(r, A, B, acts, w, d)
        self.assertTrue(torch.all(g[:, 0]==0))
        for i in range(2):
            lhs = torch.cat((w[i].sqrt()[:, None]*A[i], d[i].sqrt().diag()))
            costs = []
            for j, act in enumerate(acts):
                rhs = torch.cat((w[i].sqrt()*(r[i]-B[i]@act), r.new_zeros(3)))
                exact = torch.linalg.lstsq(lhs, rhs).solution
                torch.testing.assert_close(x[i, j], exact)
                costs.append(.5*(lhs@exact-rhs).square().sum())
            torch.testing.assert_close(g[i], costs[0]-torch.stack(costs))

    def test_autograd(self):
        r,A,B,acts,w,d = self.sample()
        self.assertTrue(torch.autograd.gradcheck(
            lambda *args: joint(*args[:3], acts, *args[3:]),
            tuple(t.requires_grad_() for t in (r,A,B,w,d))))

    def test_candidate_permutation_and_no_pair(self):
        args = self.sample()
        r,A,B,acts,w,d = args
        g,x = joint(*args)
        swap = joint(r,A,B.flip(2),acts.flip(1),w,d)
        torch.testing.assert_close(swap[0], g)
        torch.testing.assert_close(swap[1], x)
        independent,_ = joint(*args, independent=True)
        torch.testing.assert_close(g[:, :3], independent[:, :3])
        torch.testing.assert_close(independent[:, 3], g[:, 1]+g[:, 2])

    def test_expected_residual_is_anchored(self):
        args = self.sample()
        r,A,B,acts,w,d = args
        g,x = joint(*args)
        terms = torch.stack([r-(A@x[:, j, :, None]).squeeze(-1)-B@a
                             for j,a in enumerate(acts)], dim=1)
        target = (terms*g.softmax(-1)[..., None]).sum(1)
        torch.testing.assert_close(remaining(r,A,B,acts,g,x), target)

    def test_no_clean_reference_in_model_inputs(self):
        obs, ref = batch(2208, 16)
        self.assertEqual(set(obs), {"r","A","B","features"})
        for mode in ("mlp_solve", "direct", "joint","no_state"):
            head = SectionModel(mode)
            logits,x = head(obs, ACTIONS)
            self.assertEqual(x.shape,(16,4,2))
            self.assertTrue(torch.isfinite(logits).all())
            (logits.square().mean()+x.square().mean()).backward()
            grad = head.carry.weight.grad
            self.assertEqual(bool(grad.abs().max()>0), mode in ("joint","mlp_solve"))
        self.assertEqual(score(ref, fixed(obs, "fixed"))["all"]["n"],16)

    def test_exact_physical_replay(self):
        _, ref = batch(2208, 16)
        logits = torch.nn.functional.one_hot(ref["label"],4).float()
        x = ref["x"][:,None].expand(-1,4,-1)
        result = score(ref, (logits,x))["all"]
        self.assertEqual((result["mse"], result["exact"]), (0.,16))

    def test_signed_reduction_and_permutation(self):
        obs, _ = batch(2308, 6)
        f = ray_factors(obs["A"], obs["B"], "signed")
        v = obs["features"]
        y = broadcast(f, v)
        torch.testing.assert_close(y, (f @ f.transpose(1, 2)) @ v)
        p = torch.arange(23, -1, -1)
        torch.testing.assert_close(broadcast(f[:, p], v[:, p]), y[:, p])
        torch.testing.assert_close(broadcast(f.flip(2), v), y)
        # Flipping a full column changes the chosen coordinate, not the effect.
        torch.testing.assert_close(broadcast(-f, v), y)
        self.assertLess(float((f @ f.transpose(1,2)).min()), 0.)

    def test_zero_coupling_is_exact_mlp_and_controls_match_capacity(self):
        obs, _ = batch(2308, 3)
        obs["A"].zero_()
        obs["B"].zero_()
        base = SectionModel("mlp_solve")
        target = base(obs, ACTIONS)
        for kind in ("absolute","signed","shuffled"):
            m = SectionModel(kind)
            m.load_state_dict(base.state_dict(), strict=True)
            self.assertTrue(torch.isfinite(ray_factors(obs["A"],obs["B"],kind)).all())
            torch.testing.assert_close(m(obs,ACTIONS), target)


if __name__ == "__main__":
    unittest.main()
