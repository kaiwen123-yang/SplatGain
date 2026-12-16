"""S8-C: shared solve, interventions, hard commits and data isolation."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from experiments import s8_learn_data as data
    from experiments.s8_learn import analytic, decision, verify
    from experiments.s8_learn_parts import parts
    from experiments.s8_learn_revisit import balanced_order, prefix, refine
    from splatgain.competition import profile_edits
    from splatgain.learned_profile import ProfileNet, eliminate, fit_loss, signed_edges


@unittest.skipUnless(torch is not None, "optional CPU PyTorch")
class LearnedProfileChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_nonuniform_gram_matches_direct_ray_solve(self):
        rng = np.random.default_rng(1109)
        Y = rng.normal(size=(3, 28, 7))
        gram = Y.transpose(0, 2, 1) @ Y
        weights = np.array([.11, 3., .3])
        damp = np.array([.07, .3])
        sol = eliminate(*(torch.from_numpy(a[None]) for a in (gram, weights, damp)))
        y = Y.reshape(-1, 7)
        direct = profile_edits(y[:, 0], y[:, 1:3], y[:, 3:], np.eye(4), damp,
                               np.repeat(weights, 28))
        for name in ("correction", "evidence", "interaction", "gain"):
            np.testing.assert_allclose(getattr(sol, name)[0], getattr(direct, name), atol=1.e-10)

    def test_gradients_through_solve_and_signed_gram(self):
        gen = torch.Generator().manual_seed(3)
        y = torch.randn(1, 4, 14, 7, dtype=torch.float64, generator=gen)
        gram = y.transpose(-1, -2) @ y
        def forward(w, d):
            result = eliminate(gram, w.exp(), d.exp())
            return result.correction, result.gain, result.interaction
        args = tuple(torch.randn(1, n, dtype=torch.float64, generator=gen, requires_grad=True)
                     for n in (4, 2))
        self.assertTrue(torch.autograd.gradcheck(forward, args))

    def test_sign_mask_and_no_self_messages(self):
        # The first two edits have opposite projected overlap with the third.
        Y = torch.tensor([[1., 0., 0., 1., -1., 1., 1.], [2., 0., 0., 0., 2., 0., 1.]])
        gram = (Y.T @ Y)[None, None]
        sol = eliminate(gram, torch.ones(1, 1), torch.ones(1, 2))
        edges = signed_edges(sol, torch.tensor([[True, True, True, False]]))[0]
        self.assertLess(float(edges[2, 0]), 0.)
        self.assertGreater(float(edges[2, 1]), 0.)
        self.assertTrue((edges.diagonal() == 0).all())
        self.assertTrue((edges[:, 3] == 0).all() and (edges[3, :] == 0).all())

    def test_equal_parameters_and_message_removal(self):
        torch.manual_seed(77)
        y = torch.randn(3, 16, 26, 12)
        gram = y.transpose(-1, -2) @ y
        valid = torch.arange(9)[None] < torch.tensor([1, 3, 9])[:, None]
        nets = [ProfileNet(mode, data.COUNTS) for mode in ("mlp", "plain", "signed")]
        self.assertEqual(len({sum(p.numel() for p in net.parameters()) for net in nets}), 1)
        plain, signed = nets[1:]
        plain.load_state_dict(signed.state_dict())
        full = signed(gram, valid)
        cut = signed(gram, valid, "off")
        ordinary = plain(gram, valid)
        wrong = signed(gram, valid, "wrong")
        torch.testing.assert_close(cut.logits, ordinary.logits)
        torch.testing.assert_close(cut.solution.correction, ordinary.solution.correction)
        self.assertFalse(torch.allclose(full.logits[2], wrong.logits[2]))
        self.assertTrue(torch.isneginf(full.logits[~valid]).all())
        self.assertTrue((full.damping > 0).all() and (full.weights > 0).all())
        loss, _, _ = fit_loss(full, torch.tensor([0, 1, 2]), torch.zeros(3, 2))
        loss.backward()
        for head in (signed.trust, signed.prior, signed.offset, signed.blocks[0].qkv):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(float(head.weight.grad.abs().sum()), 0.)

    def test_legal_actions_and_training_seeds(self):
        self.assertTrue(set(data.TRAIN).isdisjoint(data.TEST))
        self.assertEqual(len(list(data.cases(True))), 768)
        self.assertEqual(len(list(data.cases(False))), 384)
        self.assertTrue(all(k[-1] != "minus" for k in data.cases(True)))
        for mask in data.MASKS:
            self.assertNotEqual(mask & 3, 3)
            self.assertNotEqual(mask & 12, 12)

    def test_observable_prefix_including_deadlines(self):
        self.assertEqual([prefix([30., 45.1, 60.], d) for d in (29., 30., 45., 60.)], [-1, 0, 0, 2])
        orders = [balanced_order(list(range(10)), i) for i in range(20)]
        for column in zip(*orders):
            self.assertEqual(sorted(column), sorted(list(range(10))*2))

    def test_final_readout_transplants_and_fixed_mask(self):
        obs, _ = data.scene((8107, 1, 1, 0, "clean"))
        gram, count = data.evidence(obs)
        g = torch.from_numpy(gram[None]).float()
        legal = torch.arange(9)[None] < count
        base = analytic(g, legal)
        net = ProfileNet("signed", data.COUNTS)(g, legal)
        changed = parts(g, base, net)
        self.assertEqual(changed["choice_only"].mask, decision(net).mask)
        self.assertEqual(changed["motion_only"].mask, decision(base).mask)
        for start in changed.values():
            self.assertIn(start.mask, data.legal(obs))
            initial = data.energy(obs, start)
            edit, fitted = refine(obs, start, initial)
            self.assertLessEqual(fitted, initial)
            self.assertEqual(edit.mask, start.mask)

    def test_grouped_image_and_solver_match_actual_linearization(self):
        obs, _ = data.scene((8101, 1, 1, 1, "plus"))
        gram, count = data.evidence(obs)
        base = data.door.predict(obs, data.door.Edit())
        r = obs.target-base
        self.assertAlmostEqual(gram[:, 0, 0].sum(), r @ r)
        J = data.door.jacobian(obs, data.door.Edit())
        B = np.column_stack([data.door.predict(obs, data.door.Edit(mask))-base
                             for mask in data.legal(obs)])
        exact = profile_edits(r, J, B, np.eye(count), [data.door.RIDGE]*2)
        pred = analytic(torch.from_numpy(gram[None]), torch.arange(9)[None] < count)
        np.testing.assert_allclose(data.SCALE*pred.solution.correction[0, :count],
                                   exact.correction, atol=1.e-10)
        np.testing.assert_allclose(pred.solution.gain[0, :count], exact.gain, atol=1.e-10)
        edit = decision(pred)
        self.assertIn(edit.mask, data.legal(obs))
        keep = data.door.Edit()
        loss0 = data.energy(obs, keep)
        self.assertLessEqual(verify(obs, edit, loss0)[1], loss0)
        self.assertEqual(verify(obs, data.door.Edit(camera=100.), loss0), (keep, loss0))


if __name__ == "__main__":
    unittest.main()
