"""Direction, reversibility and frozen prefix checks for footprint interventions."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from experiments.s1_footprint import SeedMap, birth_flags, masks_for_birth, resized
    from splatgain.real.sequence import Frame


@unittest.skipUnless(torch is not None, "Optional PyTorch dependency unavailable")
class FootprintChecks(unittest.TestCase):
    def setUp(self):
        z = np.ones((4, 5), dtype=np.float32)
        z[:, 3:] = 1.3
        z[0, 0] = 0.
        z[3, 0] = 9.
        self.frame = Frame("a", 0., np.diag([10., 10., 1.]), np.eye(4), np.ones((4,5,3))*.2, z)
        self.mapper = SeedMap()
        self.mapper.update(self.frame)

    def test_foreground_only_no_border_wrapping(self):
        mask = birth_flags(self.frame, self.mapper.field.center.numpy())
        v = (self.frame.depth>0) & (self.frame.depth<=8.)
        np.testing.assert_array_equal(mask, np.nonzero(v)[1]==2)

    def test_only_tangential_axes_and_no_change_to_input(self):
        state = self.mapper.fingerprint
        masks = masks_for_birth(self.frame, self.mapper.field.center.numpy(), {"random":np.random.default_rng(4)})
        self.assertEqual(int(masks["random"].sum()), 4)
        field = resized(self.mapper, masks["edge"]).field
        ratios = (field.log_scale-self.mapper.field.log_scale).exp()
        expected = torch.ones_like(ratios)
        expected[torch.from_numpy(masks["edge"]), :2] = .8
        torch.testing.assert_close(ratios, expected)
        self.assertEqual(state, self.mapper.fingerprint)

    def test_frozen_support_and_aggregation(self):
        result = json.loads((ROOT/"results/s1/footprint.json").read_text())
        for scene in result["clips"].values():
            for view in scene["views"]:
                self.assertEqual(view["edge"], sum(e["edge"] for e in scene["births"][:view["after"]]))
            for cm, methods in scene["pooled"].items():
                ref = np.sum(methods["all"]["full"]["transitions"], 1)
                for name,data in methods.items():
                    counts = np.sum([v["transitions"][cm][name] for v in scene["views"]],0)
                    np.testing.assert_array_equal(counts, data["full"]["transitions"])
                    np.testing.assert_array_equal(counts.sum(1), ref)
                    self.assertEqual(data["full"]["net"], counts[:,1].sum()-ref[1])
                    if name not in ("radius", "volume"):
                        # Shrinking a projected covariance can only move the
                        # opacity threshold crossing farther back or erase it.
                        self.assertEqual(int(np.tril(counts, -1).sum()), 0)


if __name__ == "__main__":
    unittest.main()
