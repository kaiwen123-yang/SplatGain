import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from splatgain.v3ae_factors import Factors, parameterize, objective
    from splatgain.v3ah_choices import prepare, camera, conditional, energies, options, choose, Revision


@unittest.skipUnless(torch, "torch unavailable")
class Counterfactual(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(831)
        torch.set_num_threads(1)
        n, g = 18, 3*384
        j = torch.randn((g, n), dtype=torch.float64)*.07
        self.p = Factors(j.T@j, torch.randn(n, dtype=j.dtype), torch.ones(g, dtype=j.dtype),
                         torch.randn(g, dtype=j.dtype), j)
        self.b = prepare(self.p, torch.ones(g, dtype=torch.bool))
        self.states, _ = options(self.b)
        self.assign = self.states[torch.randint(9, (g//2,))]

    def test_every_alternative_against_full_graph(self):
        p = parameterize(self.p)
        def reference(a):
            v = a.flatten()
            x = torch.linalg.solve(p.H[6:, 6:], p.f[6:]-p.U[:, 6:].T@v)
            return objective(p, torch.cat([v.new_zeros(6), x]), v)
        scores = energies(self.b, self.assign, self.states)
        for tile in (0, 129, 470):
            alt = []
            for state in self.states:
                changed = self.assign.clone()
                changed[tile] = state
                alt.append(reference(changed))
            torch.testing.assert_close(torch.stack(alt)-alt[0], scores[tile]-scores[tile, 0],
                                       atol=1.e-10, rtol=1.e-10)
        x = camera(self.b, self.assign)
        torch.testing.assert_close((p.H@x-p.f+p.U.T@self.assign.flatten())[6:], x[6:]*0.)
        self.assertEqual(int(torch.count_nonzero(x[:6])), 0)

    def test_replace_own_choice_does_not_change_its_ranking(self):
        Q, d = conditional(self.b, self.assign)
        alt = self.assign.clone()
        alt[21] = self.states[0]
        new, rhs = conditional(self.b, alt)
        self.assertTrue(torch.equal(Q, new))
        torch.testing.assert_close(d[21], rhs[21], rtol=1.e-12, atol=1.e-12)

    def test_unavailable_and_sequential(self):
        self.b.available[0, 1] = False
        self.b.available[1] = False
        states, valid = options(self.b)
        self.assertEqual(int(valid[0].sum()), 3)
        self.assertEqual(int(valid[1].sum()), 1)
        x, a = choose(self.b, mode="sequential")
        self.assertEqual(float(a[0, 1]), -.25)
        torch.testing.assert_close(a[1], states[0])
        torch.testing.assert_close(x, camera(self.b, a*0.))
        with self.assertRaises(ValueError):
            conditional(self.b, a, "unsupported")

    def test_coupling_vanishes_when_camera_is_independent(self):
        self.b.white.zero_()
        self.b.local.zero_()
        torch.testing.assert_close(energies(self.b, self.assign, self.states),
                                   energies(self.b, self.assign, self.states, "sequential"))

    def test_soft_policy_reaches_the_first_block(self):
        net = Revision(12, width=24, heads=3)
        features = torch.randn(3, 192, 12)
        b = self.b
        for name, value in vars(b).items():
            if value.is_floating_point():
                setattr(b, name, value.float())
        x, u, aux = net(b, features)
        self.assertGreater(float(aux["response"].detach().abs().max()), 0.)
        loss = (u**2).mean()+x.square().mean()
        loss.backward()
        for w in (net.input[0], net.heads[0][-1], net.heads[1][-1], net.message[0]):
            self.assertTrue(torch.isfinite(w.weight.grad).all())
            self.assertGreater(float(w.weight.grad.abs().max()), 0.)
        _, hard, _ = net(b, features, hard=True)
        self.assertTrue((hard[:, None] == self.states.float()[None]).all(-1).any(1).all())

    def test_blank_message_and_external_share_parameters(self):
        m = Revision(7, width=24, heads=3)
        e = Revision(7, kind="external", width=24, heads=3)
        e.load_state_dict(m.state_dict())
        b = self.b
        for name, value in vars(b).items():
            if value.is_floating_point():
                setattr(b, name, value.float())
        feats = torch.randn(3, 192, 7)
        left = m(b, feats, intervention="blank")
        right = e(b, feats)
        torch.testing.assert_close(left[0], right[0])
        torch.testing.assert_close(left[1], right[1])
