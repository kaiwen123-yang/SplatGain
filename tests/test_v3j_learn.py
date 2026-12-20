"""Small CPU checks for attribution, edit counts and implicit allocation gradients."""
import unittest

try:
    import torch
    from test_v3i_learn import example
    from experiments.v3i_learn_train import revise
    from experiments.v3j_learn_train import keys, STEPS
    from splatgain.v3j_learn import ARMS, Allocator, exchange, prepare, plan
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None


@unittest.skipIf(torch is None, 'requires torch')
class TestAllocation(unittest.TestCase):
    def test_chronology_and_mask(self):
        x, src = example()
        q, rev = revise(x, src, 8, .04, 2)
        self.assertRaises(ValueError, prepare, dict(q, future=q['old']), rev)
        contaminated = dict(q, cur=dict(q['cur'], witness=q['old']))
        self.assertRaises(ValueError, prepare, contaminated, rev)
        data, props = prepare(q, rev)
        score = torch.zeros_like(data['direct'])
        score[:, 0] = 100.
        a = plan(data, props, score, budget=6)
        self.assertEqual(int(a['act'].bool().sum()), 6)
        self.assertTrue(torch.equal(a['revoke'], src['count']>1))
        idx = a['revoke']
        torch.testing.assert_close(a['points'][idx, :3], src['prior'][idx, :3])
        torch.testing.assert_close(a['points'][idx, 16:], src['prior'][idx, 3:])
        b = plan(data, props, score, budget=6, no_undo=True)
        self.assertFalse(b['revoke'].any())
        self.assertEqual(b['act'].tolist(), [2]*6+[0]*2)
        self.assertRaises(ValueError, plan, data, props, score, budget=9)
        self.assertRaises(ValueError, plan, data, props, score*float('nan'), budget=3)

    def test_response_of_the_common_budget(self):
        torch.manual_seed(11)
        score = torch.randn(8, 4, requires_grad=True)
        valid = torch.ones(8, 4, dtype=torch.bool)
        valid[0, 0] = False
        affinity = torch.rand(8, 8)
        msg = exchange(score, valid, affinity, 3)
        # 20 dual bisections, N sigmoid slopes bounded by 1/4 each.
        logits = score.detach().masked_fill(~valid, -1.e4).logsumexp(-1)
        bound = len(logits)*.25*(40.+float(logits.max()-logits.min()))/2**20
        self.assertAlmostEqual(msg[:, :4].sum().item(), 3., delta=bound)
        self.assertEqual(msg[0, 0].item(), 0.)
        self.assertTrue((msg[:, :4].sum(1) <= 1.).all())
        # Raising a competing site's score takes mass away from this one.
        grad, = torch.autograd.grad(msg[1, 1], score)
        self.assertLess(float(grad[3, 2]), 0.)
        eps = torch.zeros_like(score)
        eps[3, 2] = .02
        dx = (exchange(score+eps, valid, affinity, 3)-exchange(score-eps, valid, affinity, 3))/.04
        self.assertAlmostEqual(float(grad[3, 2]), float(dx[1, 1].detach()), delta=.0002)

    def test_intervention_isolated_with_equal_capacity(self):
        x, src = example()
        data, _ = prepare(*revise(x, src, 8, .04, 3))
        counts = set()
        for arm in ARMS:
            torch.manual_seed(11)
            net = Allocator(arm, width=32, depth=2, heads=4)
            counts.add(sum(p.numel() for p in net.parameters()))
            value, first = net(data, budget=3)
            off, before = net(data, budget=3, intervene=True)
            torch.testing.assert_close(before, first)
            if arm in ('independent', 'mlp', 'plain'):
                torch.testing.assert_close(value, off)
            else:
                self.assertGreater(float((value-off).abs().max().detach()), 0.)
                value.square().mean().backward()
                for layer in (net.feedback, net.first[-1], net.blocks[-1].qkv):
                    self.assertTrue(torch.isfinite(layer.weight.grad).all())
                    self.assertGreater(float(layer.weight.grad.norm()), 0.)
            if arm == 'no_witness':
                changed = {k:torch.randn_like(t) if k in ('past','hist','direct') else t
                           for k,t in data.items()}
                torch.testing.assert_close(value, net(changed, budget=3)[0])
        self.assertEqual(len(counts), 1)

    def test_training_balance(self):
        for seed in (11, 29, 47):
            self.assertEqual({keys(seed, i) for i in range(STEPS)},
                             {(s, j, m) for s in range(3) for j in range(96) for m in range(3)})


if __name__ == '__main__':
    unittest.main()
