"""Numerical profile checks and observation-only door-frame decisions."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from splatgain.competition import profile_edits

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from experiments.s7_competition import (
        Edit, HISTORY, edited, refit_history, run_case, sample, solve,
    )


class ProfileChecks(unittest.TestCase):
    def test_all_subsets_against_weighted_augmented_lstsq(self):
        rng = np.random.default_rng(7331)
        A = rng.normal(size=(17, 3))
        A[:, 2] = A[:, 1]  # unidentifiable without the prior
        B = rng.normal(size=(17, 3))
        r, w = rng.normal(size=17), rng.uniform(0., 3., 17)
        w[::4] = 0
        d = np.array([.03, .04, .06])
        actions = np.array(list(product((0, 1), repeat=3)))
        profile = profile_edits(r, A, B, actions, d, w)
        M = np.vstack((np.sqrt(w[:, None])*A, np.diag(np.sqrt(d))))
        scores = []
        for a, x in zip(actions, profile.correction):
            b = np.r_[np.sqrt(w)*(r-B@a), np.zeros(3)]
            expected = np.linalg.lstsq(M, b, rcond=None)[0]
            np.testing.assert_allclose(x, expected, rtol=1.e-10, atol=1.e-12)
            scores.append(.5*np.linalg.norm(b-M@expected)**2)
        np.testing.assert_allclose(profile.gain, scores[0]-np.array(scores), atol=1.e-12)
        np.testing.assert_allclose(profile.interaction, profile.interaction.T, atol=1.e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(profile.interaction).min(), -1.e-12)

    def test_edit_competition_and_damping(self):
        # First two proposals duplicate the same residual. The third has
        # opposite sign. The damped residual along A is still nonzero.
        A = [[1.], [0.]]
        B = [[1., 1., -1.], [0., 0., 0.]]
        p = profile_edits([1., 0.], A, B, [[1, 0, 0], [1, 1, 0], [1, 0, 1]], [1.])
        np.testing.assert_allclose(p.gain, [.25, 0., 0.])
        np.testing.assert_allclose(p.correction[:, 0], [0., -.5, .5])
        self.assertLess(p.interaction[0, 2], 0.)

    def test_empty_menu_and_zero_weights(self):
        p = profile_edits([5.], [[1.]], np.empty((1, 0)), [[]], [.2], [0.])
        self.assertEqual(p.interaction.shape, (0, 0))
        self.assertEqual(p.gain.item(), 0.)
        self.assertEqual(p.correction.item(), 0.)

    def test_invalid_profile(self):
        args = [[1.], [[1.]], [[2.]], [[1]], [1.], [1.]]
        for index, wrong in enumerate(([np.nan], [[1., 2.]], [], [[.1]], [0.], [-1.])):
            altered = args.copy()
            altered[index] = wrong
            with self.subTest(index=index), self.assertRaises(ValueError):
                profile_edits(*altered)


@unittest.skipUnless(torch is not None, "Optional PyTorch dependency unavailable")
class DoorChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_paired_inputs_and_anchor_intervention(self):
        obs, truth = sample(7001, 1, 1, 1, HISTORY)
        shifted, _ = sample(7001, 1, 1, 1, HISTORY+.05)
        single, _ = sample(7001, 1, 1, 1, None)
        clean, _ = sample(7001, 1, 0, 0, HISTORY)
        np.testing.assert_array_equal(obs.target, clean.target)
        np.testing.assert_array_equal(obs.target, shifted.target)
        np.testing.assert_array_equal(obs.target[:len(single.target)], single.target)
        self.assertEqual(obs.proposals, shifted.proposals)
        self.assertEqual(obs.proposals, single.proposals)
        self.assertEqual(len(obs.prior.ids)+1, len(truth.field.ids))
        self.assertNotEqual(obs.prior.center[0, 0], clean.prior.center[0, 0])

    def test_birth_tracks_inverse_camera_not_old_column(self):
        obs, _ = sample(7001, 1, 1, 1, HISTORY)
        self.assertTrue(obs.proposals)
        a, b = edited(obs, Edit(1)), edited(obs, Edit(1, .05, -.04))
        self.assertAlmostEqual(float(b.center[-1, 0] - a.center[-1, 0]), -.05)
        self.assertAlmostEqual(float(b.center[0, 0] - a.center[0, 0]), -.04)
        self.assertTrue(torch.equal(a.center[1:-1], b.center[1:-1]))
        self.assertTrue(torch.equal(a.center[:-1], obs.prior.center))

    def test_anchor_registration_uses_only_past_image(self):
        obs, _ = sample(7051, 1, 1, 1, HISTORY+.05)
        target = obs.target.copy()
        target[:len(target)//2] = 100.
        fitted = refit_history(obs)
        self.assertEqual(fitted.history, refit_history(replace(obs, target=target)).history)
        self.assertLess(abs(fitted.history-HISTORY), .005)
        self.assertEqual(fitted.proposals, obs.proposals)
        with self.assertRaises(ValueError):
            refit_history(replace(obs, history=None))

    def test_refresh_changes_only_proposal_generation(self):
        before, truth = sample(7101, 1, 1, 0, HISTORY)
        after, _ = sample(7101, 1, 1, 0, HISTORY, refresh=True)
        np.testing.assert_array_equal(before.target, after.target)
        self.assertTrue(torch.equal(before.prior.center, after.prior.center))
        self.assertEqual(before.history, after.history)
        self.assertLess(abs(after.screening_tx-truth.camera), abs(truth.camera))
        # With the original proposals transplanted back, the screening pose
        # must have no remaining path to the decision.
        restored = replace(after, proposals=before.proposals)
        self.assertEqual(solve(restored), solve(before))

    def test_ranked_budget_uses_only_the_selected_nonempty_mask(self):
        for case in ((1, 1, 1), (0, 0, 0)):
            obs, _ = sample(7001, *case, HISTORY)
            plans, losses, routes = solve(obs, followup=True)
            self.assertEqual(set(routes), {"profile0", "profile2", "direct0", "direct2"})
            for name, attempted in routes.items():
                self.assertEqual(attempted > 0, bool(obs.proposals))
                self.assertIn(plans[name].mask, (0, attempted))
                self.assertLessEqual(losses[plans["branch3"]], losses[plans[name]])
                self.assertLessEqual(losses[plans[name]], losses[plans["continuous3"]])

    def test_transplant_preserves_mask_and_solver(self):
        obs, _ = sample(7001, 1, 1, 1, HISTORY)
        plans, _, _ = solve(obs, cross=True)
        seq, joint = plans["sequential3"], plans["branch3"]
        self.assertEqual(plans["sequential_refit"].mask, seq.mask)
        self.assertEqual(plans["branch_shared"], replace(seq, mask=joint.mask))
        primary, _, _ = solve(obs)
        self.assertEqual(seq, primary["sequential3"])
        self.assertEqual(joint, primary["branch3"])

    def test_current_objective_and_held_surface_audit(self):
        obs, _ = sample(7001, 1, 0, 0, HISTORY)
        plans, loss, _ = solve(obs)
        self.assertNotIn("oracle10", plans)
        for arm in ("keep", "continuous", "schur"):
            self.assertLessEqual(loss[plans["checked"]], loss[plans[arm]])
        self.assertLessEqual(loss[plans["checked_all"]], loss[plans["checked"]])
        self.assertLessEqual(loss[plans["branch3"]], loss[plans["branch1"]])
        rows = {row["arm"]: row for row in run_case(7001, 1, 1, 1, "clean")}
        for row in rows.values():
            self.assertEqual(row["wrong10"], row["near10"] + row["far10"] + row["no_hit"])
            self.assertEqual(rows["keep"]["wrong10"] - row["wrong10"],
                             row["repaired"] - row["harmed"])
            self.assertGreaterEqual(row["wrong10"], rows["oracle10"]["wrong10"])
            self.assertEqual(row["births"] - row["unmatched"] + row["omitted"], 1)
            self.assertLessEqual(row["wrong10"], row["wrong5"])
        self.assertEqual(rows["keep"]["wrong10"], rows["camera"]["wrong10"])


if __name__ == "__main__":
    unittest.main()
