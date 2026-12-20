"""Synthetic read/write and chronology checks for post-revision decisions."""
from dataclasses import replace
import unittest

try:
    import torch
    from test_v3h_learn import fixture
    from experiments.v3i_learn_train import revise
    from splatgain.v3_learn import proposal
    from splatgain.v3i_learn import (ARMS, RevisionOperator, arbitrate, encode_source,
                                    source_delta)
    from splatgain.v3b_learn import Decision
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None


def example():
    x = fixture()
    p = x['p']
    count = torch.arange(len(p))%4+1
    x['meta'][:, 1] = count.float().log1p()
    prior = torch.cat((p[:, :3]+.005, p[:, 16:]+.02), 1)
    src = dict(ids=x['ids'], count=count, last=torch.where(count>1, 8, -1),
               prior=prior, camera=torch.zeros(len(p), 3))
    return x, src


@unittest.skipIf(torch is None, 'requires PyTorch')
class RevisionTests(unittest.TestCase):
    def test_replay_rejects_future_and_preserves_untouched_sites(self):
        x, s = example()
        self.assertRaises(ValueError, revise, x, s, 7, .04, 2)
        self.assertRaises(ValueError, revise, x, dict(s, ids=s['ids'].roll(1)), 8, .04, 2)
        q, rev = revise(x, s, 8, .04, 2)
        valid = rev[:, 9].bool()
        torch.testing.assert_close(q['p'][:, :3]-x['p'][:, :3], rev[:, :3])
        self.assertFalse(rev[~valid].any())
        self.assertTrue(rev[valid, 10].all())
        torch.testing.assert_close(q['p'][valid, :3]+rev[valid, 3:6], s['prior'][valid, :3])
        torch.testing.assert_close(q['p'][valid, 16:]+rev[valid, 6:9], s['prior'][valid, 3:])
        q0, initial = revise(x, s, 8, 0., 2)
        torch.testing.assert_close(q0['p'], x['p'])
        self.assertFalse(initial[:, 10].any())

    def test_revoke_overrides_camera_and_delay(self):
        x, s = example()
        x, r = revise(x, s, 8, .04, 2)
        out = RevisionOperator(width=32, depth=2, heads=4)(x, 41, revision=r)
        raw = Decision(**{k:getattr(out, k) for k in Decision.__dataclass_fields__})
        raw = replace(raw, pose=torch.full((6,), .002), defer=torch.ones_like(raw.defer))
        mask = r[:, 9].bool()
        inverse = arbitrate(raw, source_delta(r), mask, r[:, 0]*0.-10., r[:, 0]*0.+100., 'full', x)
        self.assertTrue(torch.equal(inverse.revoke, mask))
        self.assertTrue((inverse.logits.argmax(1)[mask] == 1).all())
        self.assertFalse(inverse.defer[mask].any())
        self.assertFalse(inverse.regret[mask].any())
        p = proposal(x, inverse)
        torch.testing.assert_close(p[mask, :3], s['prior'][mask, :3])
        torch.testing.assert_close(p[mask, 16:], s['prior'][mask, 3:])
        torch.testing.assert_close(p[mask, 3:16], x['p'][mask, 3:16])

    def test_matched_ablations_and_gradients(self):
        x, s = example()
        x, r = revise(x, s, 8, .04, 3)
        params = set()
        for arm in ARMS:
            torch.manual_seed(47)
            net = RevisionOperator(arm, 32, 2, 4)
            params.add(sum(p.numel() for p in net.parameters()))
            out = net(x, 41, revision=r)
            if arm == 'no_source':
                self.assertFalse(out.revoke.any())
            (out.undo_gain.mean()+out.proposed_delta.square().mean()+out.trust_logit.mean()).backward()
            for layer in (net.source[-1], net.credibility, net.inverse, net.blocks[-1].qkv):
                self.assertTrue(torch.isfinite(layer.weight.grad).all())
                self.assertGreater(float(layer.weight.grad.norm()), 0.)
        self.assertEqual(len(params), 1)

    def test_no_revision_is_blind_to_shift_and_no_source_to_prior(self):
        x, s = example()
        x, r = revise(x, s, 8, .04, 1)
        changed = r.clone()
        changed[:, :3] *= 10.
        torch.testing.assert_close(encode_source(x, r, 'no_revision')[0],
                                   encode_source(x, changed, 'no_revision')[0])
        changed = r.clone()
        changed[:, 3:9] *= -1.
        torch.testing.assert_close(encode_source(x, r, 'no_source')[0],
                                   encode_source(x, changed, 'no_source')[0])
        net = RevisionOperator(width=32, depth=2, heads=4)
        self.assertFalse(net(x, 41).revoke.any())
        self.assertRaises(ValueError, net, dict(x, future=x['cur']), 41, revision=r)
        self.assertRaises(ValueError, net, x, 41, revision=r[:, :9])


if __name__ == '__main__':
    unittest.main()
