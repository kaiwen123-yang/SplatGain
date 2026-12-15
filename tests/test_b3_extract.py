"""B3 table orientation, per-view support, finite-difference sign and drift tests."""
import unittest

import numpy as np

from experiments.b3_extract import net, reference, states, transition_counts, verify_tables
from splatgain.decision import transitions


class PerViewTests(unittest.TestCase):
    def test_masks_direction_and_boundaries(self):
        gt = np.array([[1., 2., 3., 1., np.nan, 0.]])
        old = np.array([[.2, 2.1, np.inf, 1.25, 0., 0.]])
        full = np.array([[1.1, np.inf, 2.9, 1., 0., 0.]])
        r = reference(gt)
        t = transition_counts(states(old, r), states(full, r))
        np.testing.assert_array_equal(t, transitions(old, full, gt))
        self.assertEqual((t.sum(), net(t), t[3, 1], t[1, 3]), (4, 2, 1, 1))
        with self.assertRaises(ValueError):
            states(old[:, :-1], r)

    def test_empty_view_kept_with_zero_support(self):
        r = reference(np.zeros((1, 3)))
        a = states(np.zeros((1, 3)), r)
        self.assertEqual(transition_counts(a, a).sum(), 0)

    def test_singles_pairs_and_per_view_checks(self):
        single = np.zeros((2, 2, 4, 4), dtype=int)
        double = np.zeros((1, 2, 4, 4), dtype=int)
        # View 1 needs both points (+1). In view 2 either point suffices (-1).
        single[:, 0, 3, 1] = 1
        single[:, 1, 1, 1] = 3
        double[:, 0, 3, 1] = 1
        double[:, 1, 3, 1] = 1
        double[:, 1, 1, 1] = 2
        counts = np.array([[0, 1, 0, 0], [0, 3, 0, 0]])
        edges, b1 = np.array([[0, 1]]), single.sum(1)
        np.testing.assert_array_equal(net(single).sum(0)-net(double)[0], [1, -1])
        verify_tables(single, double, edges, counts, b1, [0])
        with self.assertRaisesRegex(ValueError, "committed marginal"):
            verify_tables(single[:, ::-1], double, edges, counts, b1, [0])
        with self.assertRaisesRegex(ValueError, "Double deletion"):
            verify_tables(single, double, edges, counts, b1, [1])
        with self.assertRaisesRegex(ValueError, "Single deletion"):
            verify_tables(single, double, edges, counts, b1.transpose(0, 2, 1), [0])

    def test_invalid_predictions(self):
        with self.assertRaises(ValueError):
            states(np.array([[np.nan]]), reference(np.ones((1, 1))))
