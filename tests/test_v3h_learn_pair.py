"""Four-branch identities and finite-sample conventions for v3h."""
import unittest

try:
    import torch
    from experiments.v3h_learn_pair import choices, energy, summary
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None


@unittest.skipIf(torch is None, 'requires torch')
class PairTests(unittest.TestCase):
    def test_measured_interaction_matches_linear_response(self):
        torch.manual_seed(12)
        J = torch.randn(12, 7, dtype=torch.double)
        w, damping = torch.rand(12, dtype=torch.double), torch.ones(7, dtype=torch.double)
        r, i, j = torch.randn(3, 12, dtype=torch.double)
        none, u, v, together = energy(torch.stack((r, r-i, r-j, r-i-j), 1), J, w, damping)
        W = torch.diag(w)
        P = W-W@J@torch.linalg.solve(J.T@W@J+damping.diag(), J.T@W)
        torch.testing.assert_close(u+v-none-together, -i@P@j)

    def test_pair_changes_joint_choice_only(self):
        single = torch.tensor([2., 1.])
        cross = torch.tensor([[0., -1.5], [-1.5, 0.]])
        self.assertEqual(choices(single, cross*0., 0, 1), 3)
        self.assertEqual(choices(single, cross, 0, 1), 1)
        self.assertEqual(choices(-single, cross, 0, 1), 0)

    def test_both_witnesses_and_thresholds(self):
        rows = []
        for seen, z in [(0, .2), (1, .0099), (1, .01), (2, -.01)]:
            row = dict(both_seen=seen, future=z, measured=1.e-9, measured_raw=0.)
            for key in ('raw', 'camera', 'joint'):
                row[key] = -.1
                row[key+'_choice'] = 3
                row[key+'_diag_choice'] = 2
                row[key+'_gain_delta'] = .02
            rows.append(row)
        s = list(summary(rows, 'example', 11))[-1]
        self.assertEqual((s['later'], s['later_correct'], s['later_positive']), (2, 1, 1))
        self.assertEqual((s['changed'], s['better'], s['worse']), (4, 4, 0))
        self.assertEqual((s['immediate'], s['correct']), (4, 0))


if __name__ == '__main__':
    unittest.main()
