"""Structure-label protocol and zero-weight behavior."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_struct_targets import soft_target

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from experiments.s8_struct import classification


class TargetTests(unittest.TestCase):
    def test_no_future_or_no_distinction(self):
        valid = np.ones(4, dtype=bool)
        for value in (None, np.full(4, 7)):
            self.assertFalse(soft_target(value, valid).any())

    def test_excludes_illegal_and_splits_highest_tie(self):
        score = np.array([100, 102, 102, 500])
        valid = np.array([True, True, True, False])
        np.testing.assert_array_equal(soft_target(score, valid), [0., .5, .5, 0.])
        np.testing.assert_array_equal(soft_target(-score, valid), [1., 0., 0., 0.])

    @unittest.skipUnless(torch is not None, "optional CPU PyTorch")
    def test_masked_rows_give_zero_gradient(self):
        logits = torch.tensor([[1., 3., 4., 2.], [0., 1., 1., -torch.inf]], requires_grad=True)
        vote = torch.tensor([[0., 0., 0., 0.], [0., .5, .5, 0.]])
        loss = classification(SimpleNamespace(logits=logits), vote)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(logits.grad[0].any())
        self.assertLess(float(logits.grad[1, 1]), 0.)
        self.assertEqual(float(logits.grad[1, 3]), 0.)


if __name__ == "__main__":
    unittest.main()
