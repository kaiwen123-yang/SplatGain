"""Structural checks on chronological fork eligibility and pixel attribution."""
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

with patch.dict(os.environ, {k: os.getenv(k, ".") for k in
    ("DATA","COR","BASE","VR","VQ","VS","VT","VU","VP","OLD","LAST","PREV","PRIOR","V3O")}):
    from experiments.v3v_roll import slots, H, compare
    from experiments.v3v_collect import validate_traces


class TestChronology(unittest.TestCase):
    def test_exact_budget(self):
        for n in (72, 59, 169, 99, 362, 452, 311):
            count = 8 if n < 300 else 96
            chosen = slots(n, count)
            self.assertEqual(len(set(chosen)), count)
            self.assertEqual(chosen, sorted(chosen))
            self.assertTrue(all(t % 2 == 1 and t + 15 < n for t in chosen))

    def test_too_short(self):
        with self.assertRaises(ValueError):
            slots(16, 1)

    def test_same_base_and_specific_gains(self):
        results = []
        edge = np.array([False, True, False, True])
        for j in range(8):
            choices = np.array([j == 0, j == 1, j != 0, False])
            raw = (choices, (~choices).astype(float), edge)
            results.append({h: (raw, (0,) * ((h-3)//2)) for h in H})
        y, _, unique = compare(results)
        self.assertTrue(torch.all(y[0, ..., :3] == 0))
        self.assertEqual(y[1, 0, 0, 0].item(), 1)
        self.assertEqual(y[1, 0, 1, 1].item(), 1)
        self.assertTrue(torch.all(unique[1, :, 0] == 1))
        self.assertTrue(torch.all(unique[2:] == 0))
        results[4][7] = (results[4][7][0], (0,))
        with self.assertRaises(ValueError):
            validate_traces(compare(results)[1])
