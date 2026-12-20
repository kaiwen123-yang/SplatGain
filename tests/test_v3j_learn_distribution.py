"""Synthetic distributional forecast integrity and controlled interventions."""
import unittest

try:
    import torch
    from test_v3i_learn import example
    from experiments.v3i_learn_train import revise
    from experiments.v3j_learn_dist_train import order, SEEDS
    from splatgain.v3j_learn import prepare
    from splatgain.v3j_learn_distribution import encode, decode, BINS, ARMS, Forecast
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None


@unittest.skipIf(torch is None, 'requires torch')
class TestDistribution(unittest.TestCase):
    def test_first_moment_conserved(self):
        x = torch.linspace(-200.,200.,1001)
        mass = encode(x)
        torch.testing.assert_close(mass.sum(-1), torch.ones_like(x))
        self.assertFalse((mass<0).any())
        torch.testing.assert_close(decode(mass.log()), x.clamp(-128.,128.))
        torch.testing.assert_close(encode(torch.tensor(BINS)), torch.eye(len(BINS)))

    def test_same_capacity_and_budget_response(self):
        x, src = example()
        packet, _ = prepare(*revise(x,src,8,.04,3))
        counts = set()
        for arm in ARMS:
            torch.manual_seed(29)
            net = Forecast(arm,width=32,depth=2,heads=4)
            counts.add(sum(p.numel() for p in net.parameters()))
            out, first = net(packet,budget=3)
            other, ref = net(packet,budget=3,disable=True)
            torch.testing.assert_close(first,ref)
            if arm=='distribution':
                self.assertGreater(float((out-other).abs().detach().amax()),0.)
                decode(out).mean().backward()
                self.assertGreater(float(net.feedback.weight.grad.norm()),0.)
            else:
                torch.testing.assert_close(other,out)
        self.assertEqual(len(counts),1)

    def test_no_fr3_update(self):
        for seed in SEEDS:
            for start in (0,576):
                self.assertEqual(sorted(order(seed,i) for i in range(start,start+576)), list(range(576)))


if __name__=='__main__':
    unittest.main()
