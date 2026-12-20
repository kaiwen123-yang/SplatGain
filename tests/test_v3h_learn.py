"""Synthetic algebra/causality checks. No RGB-D data or GPU required."""
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from splatgain.v3h_learn import (ARMS, TRAIN, JointOperator, history, incidence,
                                     load, reduced, solve, system)
    from experiments.v3h_learn_train import order
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None


def fixture():
    n = 8
    ids = torch.arange(n)
    p = torch.zeros(n, 19)
    p[:, :3] = torch.stack((ids*.002, ids*.003, 1.+ids*.005), -1)
    p[:, 3:12] = torch.eye(3).flatten()
    p[:, 12:15] = torch.tensor([-4.0, -4.8, -5.2])
    p[:, 16:] = .3
    meta = torch.stack((ids % 2, 1.+ids, ids*.1), 1)
    uv = (ids//2)[:, None, None] + torch.tensor([[[0., 0.], [1., 0.], [0., 1.], [1., 1.]]])
    pre = torch.zeros(n, 4, 5)
    post = pre.clone()
    post[..., 3] = 1.03
    post[..., 4] = 1.
    obs = torch.full((n, 4, 4), .5)
    obs[..., 3] = 1.01
    cur = dict(T=torch.eye(4), lens=torch.tensor([100., 100., 0., 0.]), uv=uv,
               pre=pre, post=post, obs=obs, inside=torch.ones(n, 4),
               normal=torch.tensor([[0., 0., 1.]]).repeat(n, 1))
    old = {k:v.clone() for k, v in cur.items()}
    old['obs'][..., 3] += .01*ids[:, None]
    return dict(p=p, ids=ids, meta=meta, cur=cur, old=old)


@unittest.skipIf(torch is None, 'requires torch')
class OperatorTests(unittest.TestCase):
    def test_profile_dense_optimum_and_pair_interaction(self):
        torch.manual_seed(11)
        J, B, r, w, damping = (torch.randn(*shape, dtype=torch.double)
                               for shape in [(17, 8), (17, 5), (17,), (17,), (8,)])
        w, damping = w.exp(), damping.exp()
        g, h, solution = reduced(J, B, r, w, damping)
        def energy(a):
            y = r-B @ a
            u = torch.linalg.lstsq(torch.cat((w.sqrt()[:, None]*J, damping.sqrt().diag())),
                                   torch.cat((w.sqrt()*y, y.new_zeros(8)))).solution
            torch.testing.assert_close(u, solution[:, 0]-solution[:, 1:] @ a)
            return .5*(w*(y-J@u).square()).sum()+.5*(damping*u.square()).sum()
        ei, ej = torch.eye(5, dtype=torch.double)[:2]
        base, i, j, both = map(energy, (ei*0., ei, ej, ei+ej))
        torch.testing.assert_close(base-i, g[0]-.5*h[0, 0])
        torch.testing.assert_close(i+j-base-both, -h[0, 1])
        args = tuple(v.requires_grad_() for v in (J, B, r, w, damping))
        self.assertTrue(torch.autograd.gradcheck(reduced, args, fast_mode=True))

    def test_shared_pixel_visibility_and_masks(self):
        x = fixture()
        v = x['cur']
        v['inside'][1, 0] = 0.
        idx, valid = incidence(v['uv'], v['inside'])
        self.assertFalse(valid[0, 1])
        self.assertFalse(valid[4].any())
        self.assertTrue(valid[3, 2])
        self.assertEqual(idx[3, 2], 0)
        _, (A, C, B, r, w) = system(x, True)
        self.assertEqual(len(r), 8*len(x['p']))
        self.assertFalse(C[:, 1::2].any())
        self.assertFalse(A[len(r)//2:].any())
        self.assertTrue((B[3] != 0).sum() > 1)
        self.assertEqual(w[4], 0)

    def test_controlled_solve(self):
        x = fixture()
        _, terms = system(x, True)
        def run(mode):
            return solve(terms, torch.zeros(8, 3), torch.zeros(6), mode)
        pose, local, score, *_ = run('full')
        self.assertGreater(float(local.abs().sum()), 0.)
        self.assertGreater(float(pose.abs().sum()), 0.)
        self.assertFalse(run('camera')[1].any())
        self.assertFalse(run('raw')[0].any())
        self.assertGreater(float((run('diag')[2]-score).abs().max()), 1.e-6)
        self.assertGreater(float((run('raw_diag')[2]-run('raw')[2]).abs().max()), 1.e-6)

    def test_history_isolation(self):
        torch.manual_seed(3)
        x = fixture()
        net = JointOperator('no_history', 32, 2, 4)
        a = net(x, 41)
        blind = dict(x, old=None)
        b = net(blind, 41)
        torch.testing.assert_close(a.delta, b.delta)
        torch.testing.assert_close(a.logits, b.logits)
        wrong = history(x, 'wrong_history')
        torch.testing.assert_close(wrong['old']['obs'], x['old']['obs'].roll(4, 0))
        torch.testing.assert_close(wrong['old']['uv'], x['old']['uv'])
        self.assertRaises(ValueError, net, dict(x, future=x['cur']), 41)
        self.assertRaises(ValueError, net, x, 37)

    def test_all_arms_train_both_halves(self):
        x = fixture()
        count = set()
        for arm in ARMS:
            torch.manual_seed(47)
            m = JointOperator(arm, 32, 2, 4)
            count.add(sum(p.numel() for p in m.parameters()))
            result = m(x, 41)
            (result.delta.abs().mean()+result.prediction.abs().mean()).backward()
            for head in [m.blocks[0].qkv, m.blocks[1].qkv, m.site, m.camera, m.feedback]:
                self.assertTrue(torch.isfinite(head.weight.grad).all())
                self.assertGreater(float(head.weight.grad.norm()), 0.)
        self.assertEqual(len(count), 1)

    def test_complete_checkpoint_only(self):
        m = JointOperator('joint', 32, 2, 4)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'model.pt'
            data = dict(format='v3h-block-v1', complete=True, scenes=list(TRAIN), arm='joint',
                        network=m.config, model=m.state_dict(), route='full', tokens=41, seed=11)
            torch.save(data, f)
            net, route, tokens = load(f, device='cpu')
            x = fixture()
            torch.testing.assert_close(net(x, tokens, route).delta, m(x, 41).delta)
            for change in (dict(complete=False), dict(scenes=['1_desk']), dict(route='no_history')):
                torch.save(dict(data, **change), f)
                self.assertRaises(ValueError, load, f, 'cpu')

    def test_registration_order(self):
        for seed in (11, 29, 47):
            for epoch in (0, 1):
                pairs = [order(seed, i+epoch*288) for i in range(288)]
                self.assertEqual(len(set(pairs)), 288)
                self.assertEqual([k for k, _ in pairs], [0, 1, 2]*96)


if __name__ == '__main__':
    unittest.main()
