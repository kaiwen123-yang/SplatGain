"""Real-window bridge. None of these tests requires sensor data or a GPU."""
from pathlib import Path
from types import SimpleNamespace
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
    from experiments.s8_bridge_data import grouped, return_target
    from experiments.s8_bridge_fit import split
    from experiments.s8_bridge_refresh import audit_action
    from experiments.s8_bridge_replay import checked_plans
    from splatgain.bridge_profile import WindowNet, analytic, inverse_loss
    from splatgain.competition import profile_edits
    from splatgain.window import Choice, RIDGE, UNITS, camera


class LinearWindow:
    def __init__(self):
        self.current = SimpleNamespace(depth=np.array([[1., 0.], [1., 2.]]))
        self.previous = SimpleNamespace(depth=np.ones((2, 2)))
        self.tracks = (np.zeros((3, 3)), np.zeros((3, 2)))
        self.visible = (True, True)
        rng = np.random.default_rng(505)
        self.r = rng.normal(size=44)
        self.J = rng.normal(size=(44, 8))
        self.B = rng.normal(size=(44, 4))
        self.B[:, 0] = 0.

    def residual(self, x, bits):
        return self.r - self.J @ x - self.B[:, int(bits[0]+2*bits[1])]


@unittest.skipUnless(torch is not None, "optional CPU PyTorch")
class BridgeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_grouped_robust_profile_and_availability(self):
        w = LinearWindow()
        gram, legal = grouped(w)
        self.assertEqual(gram.shape, (8, 13, 13))
        pred = analytic(torch.from_numpy(gram[None]), torch.from_numpy(legal[None]))
        weights = 1./np.sqrt(1.+w.r*w.r)
        exact = profile_edits(w.r, w.J, w.B, np.eye(4), RIDGE, weights)
        np.testing.assert_allclose(pred.solution.correction[0], exact.correction, atol=1.e-10)
        np.testing.assert_allclose(pred.solution.gain[0], exact.gain, atol=1.e-10)
        w.visible = (False, True)
        gram, legal = grouped(w)
        self.assertEqual(legal.tolist(), [True, False, True, False])
        self.assertTrue((gram[:, :, [10, 12]] == 0.).all())

    def test_return_target_undoes_camera_in_perturbed_chart(self):
        shift = np.array([.4, -.7, 1., .3, -1., .8, 0., 0.])
        nominal = camera(np.eye(4), shift*.7)
        noisy = camera(nominal, shift)
        origin = SimpleNamespace(center=torch.zeros(3, 3, dtype=torch.float64), ids=torch.arange(3))
        field = SimpleNamespace(center=torch.tensor([[0., 0., .035], [0., 0., 0.]], dtype=torch.float64),
                                orientation=torch.eye(3, dtype=torch.float64).expand(2, 3, 3))
        w = SimpleNamespace(view=SimpleNamespace(pose=noisy), surface=np.array([True, True]),
                            before=SimpleNamespace(field=field))
        dx = return_target(w, nominal, origin, np.array([0, 2]))
        np.testing.assert_allclose(camera(noisy, dx), nominal, atol=1.e-10)
        self.assertAlmostEqual(dx[6]*UNITS[6], -.0175)
        self.assertEqual(dx[7], 0.)

    def test_inference_has_no_room_or_case_input(self):
        torch.manual_seed(2407)
        gram, legal = grouped(LinearWindow())
        g = torch.from_numpy(gram[None]).float()
        ok = torch.from_numpy(legal[None])
        nets = [WindowNet(name) for name in ("mlp", "plain", "signed")]
        self.assertEqual(len({sum(p.numel() for p in net.parameters()) for net in nets}), 1)
        plain, signed = nets[1:]
        plain.load_state_dict(signed.state_dict())
        frozen = signed(g, ok, "off")
        torch.testing.assert_close(plain(g, ok).logits, frozen.logits)
        pred = signed(g, ok)
        self.assertGreater(float((pred.logits-frozen.logits).detach().abs().max()), 0.)
        loss = inverse_loss(pred, torch.zeros(1, 8))
        loss.backward()
        for layer in (signed.trust, signed.prior, signed.bias):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0.)

    def test_room_split_preserves_all_clones(self):
        rooms = np.repeat(list("abcde"), 48)
        training, held = split(rooms, "c")
        self.assertTrue((rooms[held] == "c").all())
        self.assertFalse((rooms[training] == "c").any())
        with self.assertRaises(ValueError):
            split(rooms[:-1], "c")

    def test_common_guard_then_force_birth_preserving_continuous_solution(self):
        w = LinearWindow()
        record = np.array([[0., 3., 3., 3., 1., 1., 0., 0., 0.]])
        plans = checked_plans(w, ["signed_11"], record)
        by_name = {row[0]: row[-1] for row in plans}
        self.assertIs(by_name["signed"], by_name["keep"])
        self.assertEqual(by_name["signed_all"].action, 3)
        np.testing.assert_array_equal(by_name["signed_all"].x, by_name["signed"].x)
        w.visible = (True, False)
        record[0, 0] = 3
        with self.assertRaises(ValueError):
            checked_plans(w, ["signed_11"], record)

    def test_refresh_rejects_mask_and_motion_drift(self):
        choice = Choice(np.linspace(-1., 1., 8), 3, 0.)
        row = {f"x{k}": f"{x:.10g}" for k, x in enumerate(choice.x*UNITS)}
        audit_action(dict(row, action="3"), choice)
        with self.assertRaises(ValueError):
            audit_action(dict(row, action="2"), choice)
        with self.assertRaises(AssertionError):
            audit_action(dict(row, action="3", x0="0.012"), choice)


if __name__ == "__main__":
    unittest.main()
