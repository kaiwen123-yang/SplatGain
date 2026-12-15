"""The 2x2 control may change only the designated readouts."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.b3_heads import ARMS, clamp_heads
from splatgain.b3.model import initialize, predict


class HeadChecks(unittest.TestCase):
    def test_frozen_logits_and_pairs(self):
        f = np.random.default_rng(76).normal(size=(1, 5, 13)).astype("f")
        edges = np.array([[[1,2],[2,4]]])
        attrs = np.ones((1,2,4), dtype="f")
        pos, neg = 3e-5, 2e-5
        _, pair, a, b = predict(f, edges, attrs, initialize(17), True)
        for heads in ARMS.values():
            params = initialize(17)
            clamp_heads(params, heads, pos, neg)
            m, pair2, a2, b2 = predict(f, edges, attrs, params, True)
            np.testing.assert_array_equal(pair2, pair)
            np.testing.assert_allclose(a2, a if heads[0] else np.log(5e-5/(1.-5e-5)), atol=1e-6)
            np.testing.assert_allclose(b2, b if heads[1] else np.log(1.5), atol=1e-6)
            if not any(heads):
                np.testing.assert_allclose(m, 1.5, atol=3e-6)

    def test_boundary_refused(self):
        for pos, neg in ((.5,.5), (0.,.1), (.1,0.)):
            with self.assertRaises(ValueError):
                clamp_heads(initialize(1), ARMS["size"], pos, neg)


if __name__ == "__main__":
    unittest.main()
