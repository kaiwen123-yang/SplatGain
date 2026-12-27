import os
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "torch unavailable")
class InputIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (os.environ.get("BASE") and os.environ.get("SG_RUN")):
            raise unittest.SkipTest("requires the research environment")
        from experiments import v3ah_examples
        from splatgain.v3w_dense import pack
        cls.ex = v3ah_examples
        torch.set_num_threads(1)
        K = torch.tensor([[125., 0., 80.], [0., 125., 60.], [0., 0., 1.]])
        cls.original = pack(torch.full((24, 120, 160), 2.), torch.rand(24, 120, 160, 3),
                            torch.eye(4)[None].repeat(24, 1, 1), K)

    def test_changed_targets_do_not_enter_inputs(self):
        from copy import deepcopy
        altered = deepcopy(self.original)
        altered.depth[list(self.ex.LABEL)] = 3.5
        altered.rgb[list(self.ex.LABEL)] = -.5
        left = self.ex.submap(self.original, self.ex.IN)
        right = self.ex.submap(altered, self.ex.IN)
        for name, value in vars(left).items():
            self.assertTrue(torch.equal(value, vars(right)[name]))
        self.assertFalse(torch.equal(self.ex.target(self.original, self.ex.LABEL)["depth"],
                                     self.ex.target(altered, self.ex.LABEL)["depth"]))

    def test_self_cannot_vote_for_its_own_birth(self):
        current = self.ex.submap(self.original, self.ex.IN)
        field = torch.zeros(1, 14)
        field[0, 2] = 2.
        owner = torch.tensor([1])
        matrix = self.ex.evidence(SimpleNamespace(field=field, owner=owner, data=current), 12)[0]
        current.depth[0].fill_(4.)
        own = self.ex.evidence(SimpleNamespace(field=field, owner=owner, data=current), 12)[0]
        self.assertTrue(torch.equal(matrix, own))
        current.depth[1].fill_(4.)
        other = self.ex.evidence(SimpleNamespace(field=field, owner=owner, data=current), 12)[0]
        self.assertFalse(torch.equal(matrix, other))

    def test_cross_exposure_dimensions_and_mask(self):
        from splatgain.v3ae_factors import Factors
        current = self.ex.submap(self.original, self.ex.IN)
        nt = len(current.T)*384
        f = Factors(torch.eye(72), torch.zeros(72), torch.ones(nt), torch.zeros(nt), torch.zeros(nt, 72))
        src = SimpleNamespace(field=torch.zeros(4, 14), owner=torch.tensor([0, 0, 5, 9]), data=current,
                              initial=torch.zeros(12, 120, 160, 5), factors=f,
                              direction=torch.zeros(4, 3), count=2)
        src.field[:, 2] = 2.
        packed = self.ex.example(current, source=src)
        self.assertEqual(packed["features"].shape, (12, 192, 70))
        self.assertEqual(int(packed["board"]["available"].sum()), 3)
        self.assertTrue(torch.isfinite(packed["features"]).all())
