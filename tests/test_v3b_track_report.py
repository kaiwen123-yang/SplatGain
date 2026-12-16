"""The event order must reproduce the entire terminal pose table exactly."""
import unittest
import numpy as np
from experiments.v3_track import dump
from experiments.v3b_track_report import check_edits


class Revisions(unittest.TestCase):
    def test_replay(self):
        issued = {i: np.eye(4) for i in range(0, 40, 8)}
        last = np.eye(4)
        last[2, 3] = .03
        changes = [dict(index=32, anchor=8, before=dump(issued[8]), after=dump(last))]
        final = dict(issued)
        final[8] = last
        events = [dict(index=i, n_revisions=int(i == 32)) for i in issued]
        result = check_edits(issued, events, changes, 3, final)
        np.testing.assert_array_equal(result[8], last)
        with self.assertRaises(ValueError):
            check_edits(issued, events, changes, 2, final)
        with self.assertRaises(ValueError):
            check_edits(issued, events, changes, 3, issued)
        for key, value in (("anchor", 32), ("before", dump(last)), ("index", 48)):
            with self.assertRaises(ValueError):
                check_edits(issued, events, [{**changes[0], key: value}], 3, final)
